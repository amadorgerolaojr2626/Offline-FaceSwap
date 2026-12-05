#!/usr/bin/env python3
"""Export the pinned FaceOcc visible-face segmentation checkpoint to ONNX.

The model predicts visible facial surface (1) versus background/occluder (0).
The exported graph accepts normalized RGB NCHW float32 at 256x256 and returns
one-channel logits. It deliberately does not claim to detect individual objects.
"""
from pathlib import Path
import hashlib
import urllib.request

import numpy as np
import onnx
import onnxruntime as ort
import torch
import segmentation_models_pytorch as smp
from safetensors.torch import load_file

MODEL_URL = (
    "https://huggingface.co/mertakin/FaceOcc/resolve/"
    "056d92f/model.safetensors"
)
WEIGHTS = Path("build/faceocc/model.safetensors")
OUTPUT = Path("build/faceocc/faceocc_visible_face_256.onnx")
INPUT_NAME = "rgb_normalized"
OUTPUT_NAME = "visible_face_logits"
SIZE = 256


def main():
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        request = urllib.request.Request(
            MODEL_URL, headers={"User-Agent": "FaceSwapStudio-FaceOcc-Exporter/1.0"}
        )
        with urllib.request.urlopen(request, timeout=120) as response, WEIGHTS.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    if WEIGHTS.stat().st_size < 10_000_000:
        raise RuntimeError("FaceOcc checkpoint download is unexpectedly small")

    model = smp.Unet(
        encoder_name="resnet18",
        encoder_depth=5,
        encoder_weights=None,
        decoder_use_norm="batchnorm",
        decoder_channels=(256, 128, 64, 32, 16),
        decoder_attention_type=None,
        decoder_interpolation="nearest",
        in_channels=3,
        classes=1,
        activation=None,
    )
    state = load_file(str(WEIGHTS), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()

    sample = torch.zeros((1, 3, SIZE, SIZE), dtype=torch.float32)
    torch.onnx.export(
        model,
        sample,
        str(OUTPUT),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes=None,
        dynamo=False,
    )
    graph = onnx.load(str(OUTPUT))
    onnx.checker.check_model(graph)

    session = ort.InferenceSession(str(OUTPUT), providers=["CPUExecutionProvider"])
    result = session.run([OUTPUT_NAME], {INPUT_NAME: np.zeros((1, 3, SIZE, SIZE), np.float32)})[0]
    if result.shape != (1, 1, SIZE, SIZE) or not np.isfinite(result).all():
        raise RuntimeError(f"Unexpected ONNX output: shape={result.shape}, finite={np.isfinite(result).all()}")

    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(f"ONNX_EXPORT_OK path={OUTPUT} bytes={OUTPUT.stat().st_size} sha256={digest}")
    print(f"INPUT={INPUT_NAME} FLOAT32 [1,3,256,256] ImageNet-normalized RGB")
    print(f"OUTPUT={OUTPUT_NAME} FLOAT32 [1,1,256,256] visible-face logits")


if __name__ == "__main__":
    main()
