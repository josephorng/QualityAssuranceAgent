"""Raise the end2end ``max_det`` (TopK ``k``) baked into an Ultralytics YOLO26 ONNX.

The exported ``output0`` is ``(batch, max_det, 6)``.  ``max_det`` is a constant in the
graph (two ``TopK`` nodes share ``/model.23/Constant_71_output_0``), so it cannot be
changed from the Python client.  When a screen holds more than ``max_det`` boxes the
client falls back to a binary-tile split (two extra YOLO passes); raising ``max_det``
keeps dense screens on a single pass.

Usage (repo root)::

    python triton/scripts/patch_yolo_max_det.py --max-det 1000
    python triton/scripts/patch_yolo_max_det.py --max-det 1000 --model yolo_ui_small

After patching, copy ``triton/model_repository/<model>/`` (model.onnx + config.pbtxt)
to the Triton host and restart / reload the model.  ``config.pbtxt`` ``output0`` dims
must match ``[ max_det, 6 ]`` (this script rewrites it).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = REPO_ROOT / "triton" / "model_repository"
TOPK_CONST_NAME = "/model.23/Constant_71_output_0"
DEFAULT_MODELS = ("yolo_ui", "yolo_ui_small")


def _read_max_det(model: onnx.ModelProto) -> int:
    for init in model.graph.initializer:
        if init.name == TOPK_CONST_NAME:
            return int(numpy_helper.to_array(init).reshape(-1)[0])
    raise SystemExit(f"initializer {TOPK_CONST_NAME!r} not found (unexpected export layout)")


def _set_dim(value_info: onnx.ValueInfoProto, old: int, new: int) -> bool:
    changed = False
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value") and dim.dim_value == old:
            dim.dim_value = new
            changed = True
    return changed


def patch_model(onnx_path: Path, max_det: int, *, backup: bool = True) -> int:
    model = onnx.load(str(onnx_path))
    old = _read_max_det(model)
    if old == max_det:
        print(f"{onnx_path}: already max_det={max_det}")
        return old
    for init in model.graph.initializer:
        if init.name == TOPK_CONST_NAME:
            arr = numpy_helper.to_array(init)
            new_init = numpy_helper.from_array(
                np.full_like(arr, max_det), name=TOPK_CONST_NAME
            )
            init.CopyFrom(new_init)
    touched = 0
    # Reshape targets that hard-code the old slot count (e.g. ``[-1, 300, 1]``).
    reshape_shape_names = {
        str(node.input[1])
        for node in model.graph.node
        if node.op_type == "Reshape" and len(node.input) > 1
    }
    for init in model.graph.initializer:
        if init.name not in reshape_shape_names:
            continue
        arr = numpy_helper.to_array(init)
        if arr.dtype.kind in "iu" and np.any(arr == old):
            init.CopyFrom(
                numpy_helper.from_array(np.where(arr == old, max_det, arr), name=init.name)
            )
            touched += 1
    for vi in model.graph.output:
        if _set_dim(vi, old, max_det):
            touched += 1
    # Intermediate shapes embed ``old`` and derived sizes (e.g. old*4, old*nc);
    # drop them so ONNX Runtime / Triton re-infer from the new TopK ``k``.
    touched += len(model.graph.value_info)
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    if backup:
        bak = onnx_path.with_suffix(f".max_det{old}.onnx.bak")
        if not bak.exists():
            shutil.copy2(onnx_path, bak)
            print(f"backup -> {bak}")
    onnx.save(model, str(onnx_path))
    print(f"{onnx_path}: max_det {old} -> {max_det} (patched {touched} shape entries)")
    return old


def patch_config(config_path: Path, max_det: int) -> None:
    text = config_path.read_text(encoding="utf-8")
    new_text, n = re.subn(
        r"(name:\s*\"output0\"[\s\S]*?dims:\s*\[\s*)\d+(\s*,\s*6\s*\])",
        rf"\g<1>{max_det}\g<2>",
        text,
        count=1,
    )
    if n != 1:
        raise SystemExit(f"could not rewrite output0 dims in {config_path}")
    config_path.write_text(new_text, encoding="utf-8")
    print(f"{config_path}: output0 dims -> [ {max_det}, 6 ]")


def verify_parity(orig: Path, patched: Path, max_det_old: int, max_det_new: int) -> None:
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = rng.random((1, 3, 1280, 1280), dtype=np.float32)
    s_old = ort.InferenceSession(str(orig), providers=["CPUExecutionProvider"])
    s_new = ort.InferenceSession(str(patched), providers=["CPUExecutionProvider"])
    in_old = s_old.get_inputs()[0].name
    out_old = s_old.run(None, {in_old: x})[0]
    out_new = s_new.run(None, {s_new.get_inputs()[0].name: x})[0]
    assert out_old.shape[1] == max_det_old, out_old.shape
    assert out_new.shape[1] == max_det_new, out_new.shape
    head = out_new[:, :max_det_old]
    if not np.allclose(head, out_old, atol=1e-4):
        raise SystemExit("parity FAILED: first max_det_old rows differ")
    print(f"parity ok: first {max_det_old} rows identical, new shape={out_new.shape}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-det", type=int, default=1000)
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
        old = patch_model(onnx_path, args.max_det, backup=not args.no_backup)
        patch_config(MODEL_REPO / name / "config.pbtxt", args.max_det)
        if orig_copy is not None:
            try:
                if old != args.max_det:
                    verify_parity(orig_copy, onnx_path, old, args.max_det)
            finally:
                orig_copy.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
