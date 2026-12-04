# Pinned Model Asset Manifest

Reviewed: 2026-12-04

This manifest records candidate model files and upstream SHA-256 values. It does **not** mean the complete model stack is approved or that the app can swap faces yet. Model files must be downloaded from the pinned upstream source, hash-verified, and inspected for ONNX tensor contracts before use.

## Verified candidate files

| Component | File | Upstream size | SHA-256 | License / status |
|---|---|---:|---|---|
| Face detector | `face_detection_yunet_2023mar.onnx` | 233 kB | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | OpenCV Zoo model-specific MIT license; candidate |
| Identity encoder | `glintr100.onnx` (AuraFace-v1) | 260,694,151 bytes | `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60` | Apache-2.0 declared by fal/AuraFace-v1; compatibility with GHOST converter is unverified |
| Face swapper | `ghost_1_256.onnx` | 515 MB | `4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924` | FaceFusion catalogue labels GHOST Apache-2.0; candidate |
| Embedding converter | `crossface_ghost.onnx` | 22.1 MB | `9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957` | FaceFusion GHOST model pairing; candidate |

## Pinned source locations

- YuNet: https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- AuraFace-v1: https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx
- GHOST: https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/ghost_1_256.onnx
- GHOST converter: https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_ghost.onnx

## Critical compatibility gate

AuraFace-v1 emits a 512-dimensional embedding, but matching the dimensionality of GHOST's original ArcFace encoder is not proof that its embedding distribution matches the converter's training input. Do not connect AuraFace to `crossface_ghost.onnx` until the actual ONNX tensor contracts are inspected and a real consenting-adult still-image test confirms a plausible identity-conditioned output.

The GHOST swapper is large (about 515 MB), and AuraFace is about 261 MB. Device storage, RAM use, CPU latency, and thermal behavior must be tested on the target MediaTek ARM64 phone. No model weights are bundled in the APK at this stage.

## Current implementation state

- ONNX Runtime CPU session bootstrap: implemented.
- SHA-256 file verification: implemented.
- Video frame decoding helper: implemented.
- Five-point ArcFace alignment math: implemented.
- YuNet inference, identity embedding, GHOST converter/swapper inference, face compositing, and MP4 export: not implemented.
- Start action: intentionally disabled.

## References

- FaceFusion GHOST model metadata and pairing: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- GHOST model file and published SHA-256: https://huggingface.co/facefusion/models-3.0.0/blob/728b9659bd9691bf32cbf7f61af478d94b7ba81e/ghost_1_256.onnx
- GHOST converter file and published SHA-256: https://huggingface.co/facefusion/models-3.4.0/blob/main/crossface_ghost.onnx
- YuNet file and published SHA-256: https://huggingface.co/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- AuraFace-v1 file, Apache-2.0 declaration, and published SHA-256: https://huggingface.co/fal/AuraFace-v1/blob/main/glintr100.onnx
