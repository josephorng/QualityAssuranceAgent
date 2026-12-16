"""Make an Ultralytics YOLO ONNX accept a ``uint8`` image instead of ``float32 / 255``.

The client used to send a ``float32`` ``(1, 3, 1280, 1280)`` tensor (about 20 MB) per
request.  On a VM talking to a remote Triton host that transfer dominates the YOLO wall
time and also competes with UIA calls on the same machine.  This patch prepends
``Cast(uint8 -> float32)`` and ``Div(255)`` to the graph and changes the graph input
``images`` to ``uint8``, so the client can send the letterboxed RGB pixels as-is (about
5 MB).  The arithmetic is identical to ``arr.astype(np.float32) / 255.0``.

Usage (repo root)::

    python triton/scripts/patch_yolo_uint8_input.py --verify
    python triton/scripts/patch_yolo_uint8_input.py --model yolo_ui_small

After patching, copy ``triton/model_repository/<model>/`` (model.onnx + config.pbtxt)
to the Triton host; polling picks it up.  The client auto-detects an old ``FP32`` model
and falls back (see ``cua_mcp/vision_triton.py``), so client and server can be updated
in either order.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = REPO_ROOT / "triton" / "model_repository"
DEFAULT_MODELS = ("yolo_ui", "yolo_ui_small")
SCALE_NAME = "uint8_input_scale_255"


def patch_model(onnx_path: Path, *, backup: bool = True) -> bool:
    model = onnx.load(str(onnx_path))
    graph = model.graph
    if len(graph.input) != 1:
        raise SystemExit(f"{onnx_path}: expected exactly 1 graph input, got {len(graph.input)}")
    inp = graph.input[0]
    if inp.type.tensor_type.elem_type == TensorProto.UINT8:
        print(f"{onnx_path}: input already uint8")
        return False
    if inp.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise SystemExit(f"{onnx_path}: unexpected input type {inp.type.tensor_type.elem_type}")
    name = inp.name
    inner = f"{name}_fp32_normalized"
    cast_out = f"{name}_cast_fp32"

    if any(
        attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for node in graph.node
        for attr in node.attribute
    ):
        raise SystemExit(f"{onnx_path}: subgraphs reference the input; not supported")

    renamed = 0
    for node in graph.node:
        for i, src in enumerate(node.input):
            if src == name:
                node.input[i] = inner
                renamed += 1
    if renamed == 0:
        raise SystemExit(f"{onnx_path}: input {name!r} is not consumed by any node")

    cast = helper.make_node(
        "Cast", [name], [cast_out], name="uint8_input_cast", to=TensorProto.FLOAT
    )
    div = helper.make_node(
        "Div", [cast_out, SCALE_NAME], [inner], name="uint8_input_div255"
    )
    old_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend([cast, div, *old_nodes])
    graph.initializer.append(
        numpy_helper.from_array(np.array(255.0, dtype=np.float32), name=SCALE_NAME)
    )
    inp.type.tensor_type.elem_type = TensorProto.UINT8

    onnx.checker.check_model(model)
    if backup:
        bak = onnx_path.with_suffix(".fp32_input.onnx.bak")
        if not bak.exists():
            shutil.copy2(onnx_path, bak)
            print(f"backup -> {bak}")
    onnx.save(model, str(onnx_path))
    print(f"{onnx_path}: input {name!r} float32 -> uint8 (rewired {renamed} consumers)")
    return True


def patch_config(config_path: Path) -> None:
    text = config_path.read_text(encoding="utf-8")
    new_text, n = re.subn(
        r"(name:\s*\"images\"\s*data_type:\s*)TYPE_FP32",
        r"\g<1>TYPE_UINT8",
        text,
        count=1,
    )
    if n != 1:
        if re.search(r"name:\s*\"images\"\s*data_type:\s*TYPE_UINT8", text):
            print(f"{config_path}: already TYPE_UINT8")
            return
        raise SystemExit(f"could not rewrite images data_type in {config_path}")
    config_path.write_text(new_text, encoding="utf-8")
    print(f"{config_path}: images data_type -> TYPE_UINT8")


def verify_parity(orig: Path, patched: Path) -> None:
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    u8 = rng.integers(0, 256, size=(1, 3, 1280, 1280), dtype=np.uint8)
    f32 = u8.astype(np.float32) / 255.0
    s_old = ort.InferenceSession(str(orig), providers=["CPUExecutionProvider"])
    s_new = ort.InferenceSession(str(patched), providers=["CPUExecutionProvider"])
    out_old = s_old.run(None, {s_old.get_inputs()[0].name: f32})[0]
    out_new = s_new.run(None, {s_new.get_inputs()[0].name: u8})[0]
    if out_old.shape != out_new.shape or not np.array_equal(out_old, out_new):
        diff = float(np.max(np.abs(out_old - out_new))) if out_old.shape == out_new.shape else -1.0
        raise SystemExit(f"parity FAILED: shapes {out_old.shape}/{out_new.shape} max_diff={diff}")
    print(f"parity ok: outputs identical, shape={out_new.shape}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", help="model dir name (repeatable)")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--verify", action="store_true", help="ORT parity check (slow, CPU)")
    args = ap.parse_args()
    models = tuple(args.model) if args.model else DEFAULT_MODELS
    for name in models:
        onnx_path = MODEL_REPO / name / "1" / "model.onnx"
        if not onnx_path.is_file():
            print(f"skip {name}: {onnx_path} missing")
            continue
        orig_copy = None
        if args.verify:
            orig_copy = onnx_path.with_name("_orig_for_verify.onnx")
            shutil.copy2(onnx_path, orig_copy)
        try:
            changed = patch_model(onnx_path, backup=not args.no_backup)
            patch_config(MODEL_REPO / name / "config.pbtxt")
            if orig_copy is not None and changed:
                verify_parity(orig_copy, onnx_path)
        finally:
            if orig_copy is not None:
                orig_copy.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
