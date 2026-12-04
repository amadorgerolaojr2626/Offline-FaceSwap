#!/usr/bin/env python3
"""Download pinned candidate ONNX files, verify SHA-256, and inspect graph contracts."""
from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import urllib.request

import onnx

ROOT = pathlib.Path("model-validation-cache")
ASSETS = {
    "yunet": {
        "file": "face_detection_yunet_2023mar.onnx",
        "url": "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
    "auraface": {
        "file": "glintr100.onnx",
        "url": "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx",
        "sha256": "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60",
    },
    "ghost": {
        "file": "ghost_1_256.onnx",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/ghost_1_256.onnx",
        "sha256": "4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924",
    },
    "ghost_converter": {
        "file": "crossface_ghost.onnx",
        "url": "https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_ghost.onnx",
        "sha256": "9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957",
    },
}


def download_and_verify(name: str, item: dict) -> pathlib.Path:
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / item["file"]
    if not target.exists():
        temp = target.with_suffix(target.suffix + ".part")
        digest = hashlib.sha256()
        request = urllib.request.Request(
            item["url"], headers={"User-Agent": "Offline-FaceSwap-model-validator/1.0"}
        )
        with urllib.request.urlopen(request, timeout=90) as response, temp.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual.lower() != item["sha256"].lower():
            temp.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: SHA-256 mismatch: {actual}")
        temp.replace(target)
    else:
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual.lower() != item["sha256"].lower():
            raise RuntimeError(f"{name}: cached SHA-256 mismatch: {actual}")
    print(f"\n## {name}: {target.stat().st_size:,} bytes; SHA-256 verified")
    return target


def shape_text(value_info) -> str:
    tensor = value_info.type.tensor_type
    dims = []
    for dim in tensor.shape.dim:
        if dim.dim_value:
            dims.append(str(dim.dim_value))
        elif dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    return f"{value_info.name}: dtype={tensor.elem_type}, shape=[{', '.join(dims)}]"


def inspect(name: str, path: pathlib.Path) -> None:
    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)
    graph = model.graph
    initializer_names = {value.name for value in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializer_names]
    print("Inputs:")
    for value in inputs:
        print("  " + shape_text(value))
    print("Outputs:")
    for value in graph.output:
        print("  " + shape_text(value))


def main() -> int:
    for name, item in ASSETS.items():
        path = download_and_verify(name, item)
        inspect(name, path)
    print("\nAll candidate files passed SHA-256 and ONNX graph checks.")
    print("This does not prove embedding compatibility or Android runtime performance.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"MODEL VALIDATION FAILED: {error}", file=sys.stderr)
        raise
