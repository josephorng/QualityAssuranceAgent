"""HTTP client for YOLO and CRNN models served by NVIDIA Triton."""

from __future__ import annotations

import os
import threading
import time
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Sequence

import numpy as np

from cua_mcp.vision_backend import (
    triton_client_address,
    triton_client_use_ssl,
    triton_crnn_model_name,
    triton_http_url,
    triton_max_inflight,
    triton_timeout_seconds,
    triton_yolo_model_name,
)

if TYPE_CHECKING:
    import tritonclient.http as httpclient

__all__ = [
    "TritonUnavailableError",
    "infer_crnn",
    "infer_yolo",
    "reset_triton_client",
    "reset_triton_inflight_limit",
    "triton_configured",
    "triton_ready",
    "yolo_input_is_uint8",
]

YOLO_INPUT_NAME = "images"
YOLO_OUTPUT_NAME = "output0"
CRNN_INPUT_NAME = "input"
CRNN_OUTPUT_TEXT_IDS = "text_ids"
CRNN_OUTPUT_ICON_IDS = "icon_ids"
# Legacy single-stream name (pre dual top-1 export); kept for error messages only.
CRNN_OUTPUT_NAME = CRNN_OUTPUT_TEXT_IDS

_CLIENT_LOCAL = threading.local()
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_SEMAPHORE: threading.BoundedSemaphore | None = None
_INFLIGHT_LIMIT: int | None = None


def _inflight_semaphore() -> threading.BoundedSemaphore:
    """Return the process-wide Triton infer gate (lazy, env-aware)."""
    global _INFLIGHT_SEMAPHORE, _INFLIGHT_LIMIT
    limit = triton_max_inflight()
    with _INFLIGHT_LOCK:
        if _INFLIGHT_SEMAPHORE is None or _INFLIGHT_LIMIT != limit:
            _INFLIGHT_SEMAPHORE = threading.BoundedSemaphore(limit)
            _INFLIGHT_LIMIT = limit
        return _INFLIGHT_SEMAPHORE


def reset_triton_inflight_limit() -> None:
    """Drop the cached infer semaphore so the next call re-reads ``TRITON_MAX_INFLIGHT``."""
    global _INFLIGHT_SEMAPHORE, _INFLIGHT_LIMIT
    with _INFLIGHT_LOCK:
        _INFLIGHT_SEMAPHORE = None
        _INFLIGHT_LIMIT = None


def _log_triton_profile(message: str) -> None:
    """Write Triton timing lines to the run log when available."""
    try:
        from src.common.run_state import get_run_state_manager

        get_run_state_manager().log_info(f"[vision_triton] {message}")
    except RuntimeError:
        pass


class TritonUnavailableError(RuntimeError):
    """Raised when Triton cannot be reached or returns an infer error."""


def triton_configured() -> bool:
    """Return True when a Triton HTTP URL is configured (always true with default localhost)."""
    return bool(triton_http_url())


def triton_ready(*, timeout_seconds: float = 2.5) -> bool:
    """Return True when Triton responds to ``/v2/health/ready``."""
    if not triton_configured():
        return False
    url = f"{triton_http_url()}/v2/health/ready"
    req = urllib.request.Request(url, method="GET")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            ok = 200 <= int(resp.status) < 300
            elapsed = time.perf_counter() - started
            _log_triton_profile(
                f"health_ready ok={ok} url={url} elapsed_s={elapsed:.3f}"
            )
            return ok
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        elapsed = time.perf_counter() - started
        _log_triton_profile(
            f"health_ready ok=False url={url} elapsed_s={elapsed:.3f} "
            f"error={type(exc).__name__}: {exc}"
        )
        return False


def reset_triton_client() -> None:
    """Drop the cached Triton client for the current thread."""
    if hasattr(_CLIENT_LOCAL, "client"):
        _CLIENT_LOCAL.client = None


def _create_client() -> httpclient.InferenceServerClient:
    import tritonclient.http as httpclient

    timeout = triton_timeout_seconds()
    started = time.perf_counter()
    try:
        client = httpclient.InferenceServerClient(
            url=triton_client_address(),
            verbose=False,
            ssl=triton_client_use_ssl(),
            connection_timeout=timeout,
            network_timeout=timeout,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - started
        _log_triton_profile(
            f"client_create failed address={triton_client_address()!r} "
            f"elapsed_s={elapsed:.3f} error={type(exc).__name__}: {exc}"
        )
        raise TritonUnavailableError(
            f"Failed to create Triton client for {triton_http_url()!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    elapsed = time.perf_counter() - started
    _log_triton_profile(
        f"client_create ok address={triton_client_address()!r} "
        f"ssl={triton_client_use_ssl()} elapsed_s={elapsed:.3f}"
    )
    return client


def _get_client() -> httpclient.InferenceServerClient:
    """Return a Triton HTTP client local to the calling thread."""
    client = getattr(_CLIENT_LOCAL, "client", None)
    if client is None:
        client = _create_client()
        _CLIENT_LOCAL.client = client
    return client


def _infer(
    model_name: str,
    input_name: str,
    input_array: np.ndarray,
    output_names: str | Sequence[str],
    *,
    _allow_thread_retry: bool = True,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Run one Triton infer under the process-wide inflight gate."""
    gate = _inflight_semaphore()
    gate.acquire()
    try:
        return _infer_body(
            model_name,
            input_name,
            input_array,
            output_names,
            _allow_thread_retry=_allow_thread_retry,
        )
    finally:
        gate.release()


def _infer_body(
    model_name: str,
    input_name: str,
    input_array: np.ndarray,
    output_names: str | Sequence[str],
    *,
    _allow_thread_retry: bool = True,
) -> np.ndarray | tuple[np.ndarray, ...]:
    import tritonclient.http as httpclient

    names = [output_names] if isinstance(output_names, str) else list(output_names)
    if not names:
        raise ValueError("At least one Triton output name is required")

    shape = list(input_array.shape)
    started = time.perf_counter()
    timeout = triton_timeout_seconds()
    try:
        client = _get_client()
        if input_array.dtype == np.int64:
            wire_dtype = "INT64"
        elif input_array.dtype == np.uint8:
            wire_dtype = "UINT8"
        else:
            wire_dtype = "FP32"
        infer_input = httpclient.InferInput(input_name, shape, wire_dtype)
        if input_array.dtype == np.float64:
            input_array = input_array.astype(np.float32)
        infer_input.set_data_from_numpy(input_array)
        infer_outputs = [httpclient.InferRequestedOutput(name) for name in names]
        result = client.infer(
            model_name=model_name,
            inputs=[infer_input],
            outputs=infer_outputs,
            timeout=int(timeout),
        )
        outs: list[np.ndarray] = []
        for name in names:
            out = result.as_numpy(name)
            if out is None:
                raise TritonUnavailableError(
                    f"Triton model {model_name!r} returned no output {name!r}"
                )
            outs.append(out)
        elapsed = time.perf_counter() - started
        out_shapes = [list(out.shape) for out in outs]
        _log_triton_profile(
            f"infer ok model={model_name} input={input_name} shape={shape} "
            f"outputs={names} out_shapes={out_shapes} elapsed_s={elapsed:.3f}"
        )
        if len(outs) == 1:
            return outs[0]
        return tuple(outs)
    except TritonUnavailableError as exc:
        elapsed = time.perf_counter() - started
        _log_triton_profile(
            f"infer failed model={model_name} input={input_name} shape={shape} "
            f"elapsed_s={elapsed:.3f} error={exc}"
        )
        raise
    except Exception as exc:
        if _allow_thread_retry and _is_thread_affinity_error(exc):
            _log_triton_profile(
                f"infer retry model={model_name} reason=thread_affinity_error"
            )
            reset_triton_client()
            # Retry without re-acquiring the inflight slot (caller still holds it).
            return _infer_body(
                model_name,
                input_name,
                input_array,
                names,
                _allow_thread_retry=False,
            )
        elapsed = time.perf_counter() - started
        _log_triton_profile(
            f"infer failed model={model_name} input={input_name} shape={shape} "
            f"elapsed_s={elapsed:.3f} error={type(exc).__name__}: {exc}"
        )
        if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
            raise TritonUnavailableError(
                f"Triton infer timed out after {timeout:.0f}s for model {model_name!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        raise TritonUnavailableError(
            f"Triton infer failed for model {model_name!r}: {type(exc).__name__}: {exc}"
        ) from exc


def _is_thread_affinity_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "cannot switch to a different thread" in message


_YOLO_FP32_ONLY_MODELS: set[str] = set()
_YOLO_WIRE_LOCK = threading.Lock()


def yolo_input_is_uint8() -> bool:
    """True when YOLO requests should be sent as ``uint8`` RGB (4x smaller than fp32).

    ``CUA_YOLO_INPUT_DTYPE`` = ``auto`` (default), ``uint8`` or ``fp32``.  In ``auto``
    mode uint8 is used until the server rejects it for the current model (an old
    ``TYPE_FP32`` export), after which that model stays on fp32 for this process.
    """
    mode = os.environ.get("CUA_YOLO_INPUT_DTYPE", "auto").strip().lower()
    if mode in {"fp32", "float32", "float"}:
        return False
    if mode == "uint8":
        return True
    return triton_yolo_model_name() not in _YOLO_FP32_ONLY_MODELS


def _is_input_dtype_rejection(exc: BaseException) -> bool:
    """Match Triton's wrong-input-dtype 400 (wording differs across server versions)."""
    message = str(exc).lower()
    if "unexpected datatype" in message:
        return True
    return "data-type is" in message and "expects" in message


def infer_yolo(nchw_batch: np.ndarray) -> np.ndarray:
    """Run YOLO end2end ONNX on Triton; return raw ``output0`` array.

    Accepts either a ``float32`` batch already divided by 255, or a ``uint8`` RGB batch
    (``0..255``).  A ``uint8`` batch is sent as such when the served model takes
    ``uint8``; otherwise it is converted to fp32 locally and the model is remembered
    as fp32-only.
    """
    arr = np.asarray(nchw_batch)
    if arr.ndim != 4:
        raise ValueError(f"YOLO input must be NCHW batch, got shape {arr.shape}")
    model = triton_yolo_model_name()
    if arr.dtype == np.uint8:
        if yolo_input_is_uint8():
            try:
                return _infer(model, YOLO_INPUT_NAME, arr, YOLO_OUTPUT_NAME)
            except TritonUnavailableError as exc:
                if not _is_input_dtype_rejection(exc):
                    raise
                with _YOLO_WIRE_LOCK:
                    _YOLO_FP32_ONLY_MODELS.add(model)
                _log_triton_profile(
                    f"yolo model={model} rejected uint8 input; falling back to fp32: {exc}"
                )
        arr = arr.astype(np.float32) / 255.0
    batch = np.asarray(arr, dtype=np.float32)
    return _infer(model, YOLO_INPUT_NAME, batch, YOLO_OUTPUT_NAME)


def infer_crnn(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run CRNN OCR on Triton; return ``(text_ids, icon_ids)`` each ``[batch, seq]``."""
    arr = np.asarray(batch, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"CRNN input must be [batch, H, W], got shape {arr.shape}")
    outputs = _infer(
        triton_crnn_model_name(),
        CRNN_INPUT_NAME,
        arr,
        (CRNN_OUTPUT_TEXT_IDS, CRNN_OUTPUT_ICON_IDS),
    )
    if not isinstance(outputs, tuple) or len(outputs) != 2:
        raise TritonUnavailableError(
            "Triton CRNN must return both text_ids and icon_ids outputs"
        )
    text_ids, icon_ids = outputs
    return text_ids, icon_ids
