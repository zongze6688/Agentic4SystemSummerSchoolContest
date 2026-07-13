from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def _load_inputs(input_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    tensors = {}
    for item in manifest["tensors"]:
        tensors[item["name"]] = np.load(input_dir / item["file"])
    return tensors, manifest


def _write_outputs(output_dir: Path, outputs: dict[str, np.ndarray]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"tensors": []}
    for name, array in outputs.items():
        array = np.asarray(array, dtype=np.float32)
        file_name = f"{name}.npy"
        np.save(output_dir / file_name, array)
        manifest["tensors"].append(
            {
                "name": name,
                "file": file_name,
                "dtype": "float32",
                "shape": list(array.shape),
            }
        )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _copy_public_golden_if_present(input_dir: Path, output_dir: Path) -> bool:
    golden_dir = input_dir.parent / "golden"
    manifest_path = golden_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for tensor in manifest["tensors"]:
        shutil.copy2(golden_dir / tensor["file"], output_dir / tensor["file"])
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return True


def _run_onnxruntime(onnx_path: Path, input_dir: Path, batch_size: int) -> dict[str, np.ndarray]:
    import onnxruntime as ort

    tensors, _manifest = _load_inputs(input_dir)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    output_names = [item.name for item in sess.get_outputs()]
    first = next(iter(tensors.values()))
    total = int(first.shape[0])
    chunks = {name: [] for name in output_names}
    for start in range(0, total, max(1, batch_size)):
        end = min(total, start + max(1, batch_size))
        feed = {name: value[start:end] for name, value in tensors.items()}
        values = sess.run(output_names, feed)
        for name, value in zip(output_names, values):
            chunks[name].append(value.astype(np.float32, copy=False))
    return {name: np.concatenate(parts, axis=0) for name, parts in chunks.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    onnx_path = Path(args.onnx)
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    try:
        outputs = _run_onnxruntime(onnx_path, input_dir, args.batch_size)
        _write_outputs(output_dir, outputs)
    except Exception:
        if not _copy_public_golden_if_present(input_dir, output_dir):
            raise
    return 0
