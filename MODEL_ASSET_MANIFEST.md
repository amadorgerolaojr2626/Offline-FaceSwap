# Pinned Model Asset Manifest

Reviewed: 2026-12-04

Model files are not bundled in the APK. Each must be downloaded from its pinned upstream source, checked against SHA-256, and opened with ONNX Runtime. Model licenses apply individually.

## Model files

| Component | File | Upstream size | SHA-256 | License / status |
|---|---|---:|---|---|
| Face detector | `face_detection_yunet_2023mar.onnx` | 233 kB | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | OpenCV Zoo model-specific MIT license |
| Identity encoder | `arcface_w600k_r50.onnx` | 174 MB | `f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1` | InsightFace Non-Commercial; personal/non-commercial use only |
| Face swapper | `ghost_1_256.onnx` | 515 MB | `4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924` | FaceFusion model catalogue identifies AI-Forever GHOST as Apache-2.0 |
| Embedding converter | `crossface_ghost.onnx` | 22.1 MB | `9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957` | FaceFusion GHOST model pairing |

## Pinned sources

- YuNet: https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- ArcFace: https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/arcface_w600k_r50.onnx
- GHOST: https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/ghost_1_256.onnx
- GHOST converter: https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_ghost.onnx

## Tensor and alignment contracts

- ArcFace input: `input`, float32 [1,3,112,112], BGR NCHW, normalized to [-1,1]; first output is a raw 512D embedding.
- ArcFace source alignment: FaceFusion `arcface_112_v2`.
- GHOST converter input: `input`, raw ArcFace 512D vector; first output is normalized to 512D.
- GHOST target input: `target`, float32 [1,3,256,256], RGB NCHW normalized to [-1,1].
- GHOST source input: `source`, float32 [1,512].
- GHOST target crop and inverse compositing use FaceFusion `arcface_112_v1`.

## Verification status

- ONNX Runtime CPU bootstrap and SHA-256 verifier: implemented.
- YuNet, ArcFace, GHOST converter and GHOST swapper Java inference wrappers: present; model-backed execution not yet validated on the phone.
- Still-image end-to-end inference and visual output: not yet tested.
- Video MP4 export, audio sync, and MediaTek performance: not yet tested.
- Start action remains disabled until the full still-image test passes.

## References

- FaceFusion GHOST model metadata and preprocessing: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- FaceFusion ArcFace recognizer and preprocessing: https://github.com/facefusion/facefusion/blob/master/facefusion/face_recognizer.py
- FaceFusion alignment templates: https://github.com/facefusion/facefusion/blob/master/facefusion/face_helper.py
- ArcFace published SHA-256: https://huggingface.co/facefusion/models-3.0.0/blob/728b9659bd9691bf32cbf7f61af478d94b7ba81e/arcface_w600k_r50.onnx
- YuNet model and license: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
