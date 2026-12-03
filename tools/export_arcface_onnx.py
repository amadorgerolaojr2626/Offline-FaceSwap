#!/usr/bin/env python3
"""Export the ReSwapper IResNet-50 ArcFace checkpoint to a fixed-shape ONNX model.

Run from the repository root:
  python -m pip install torch onnx
  python tools/export_arcface_onnx.py arcface_w600k_r50.pth arcface.onnx --source-root C:/ReSwapper

This script only converts public model weights. It never reads user photos or videos.
"""
import argparse
import sys
from collections.abc import Mapping
from pathlib import Path

import torch


def unwrap_state_dict(value):
    if not isinstance(value, Mapping):
        raise TypeError("Checkpoint does not contain a state dictionary.")
    for key in ("state_dict", "model", "backbone"):
        nested = value.get(key)
        if isinstance(nested, Mapping):
            return unwrap_state_dict(nested)
    state = dict(value)
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: tensor for key, tensor in state.items()}
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, help="arcface_w600k_r50.pth")
    parser.add_argument("output", type=Path, help="Output arcface.onnx")
    parser.add_argument("--source-root", type=Path, default=Path.cwd(),
                        help="Path to the official ReSwapper source folder containing iresnet.py")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    source_root = args.source_root.resolve()
    if not (source_root / "iresnet.py").is_file():
        parser.error(f"Could not find iresnet.py under {source_root}")
    sys.path.insert(0, str(source_root))
    from iresnet import iresnet50

    # weights_only=True avoids unrestricted pickle deserialization.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = unwrap_state_dict(checkpoint)

    model = iresnet50()
    model.load_state_dict(state, strict=True)
    model.eval()

    sample = torch.zeros(1, 3, 112, 112, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            sample,
            str(args.output),
            input_names=["input"],
            output_names=["embedding"],
            opset_version=17,
            do_constant_folding=True,
            dynamic_axes=None,
            dynamo=False,
        )

    print(f"Created {args.output} ({args.output.stat().st_size:,} bytes)")
    print("Expected input: RGB NCHW [1,3,112,112], values in [-1,1]")
    print("Expected output: [1,512] ArcFace embedding")


if __name__ == "__main__":
    main()
