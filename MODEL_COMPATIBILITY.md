# Model Compatibility Review

Reviewed: 2026-12-04

## Best current swapper candidate: GHOST ONNX

The current FaceFusion model catalogue identifies these GHOST assets as Apache-2.0:

- `ghost_1_256.onnx`, `ghost_2_256.onnx`, and `ghost_3_256.onnx` (AI-Forever, 2022)
- `crossface_ghost.onnx` (the embedding-converter model used with the GHOST swapper)

The FaceFusion catalogue records the GHOST input template as `arcface_112_v1`, 256x256 input, mean 0.5 and standard deviation 0.5. This is a concrete candidate for our ONNX Runtime CPU path and avoids selecting the separately restricted INSwapper weights.

References:
- https://github.com/ai-forever/ghost (repository lists Apache-2.0 and describes image/video face swapping)
- https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py (model metadata, input template and asset names)

## Important unresolved model dependencies

GHOST is not a single-file solution. Its original inference implementation also initializes an ArcFace identity encoder and a face detector/landmarker. Those weights and their licenses must be checked independently. We must not assume that the GHOST swapper's Apache-2.0 metadata automatically covers the detector, recognition model, landmark model, or any converted asset.

A possible detector lead is the small SCRFD-style ONNX model documented at:
- https://huggingface.co/jeandudey/scrfd-500m-bn

Its model card states Apache-2.0, describes training from scratch on CC BY Open Images V7 face images, and lists an ONNX export. It does not provide facial keypoints, so a separately licensed landmark/alignment solution is still required.

## Excluded or not selected

- INSwapper: FaceFusion's current catalogue marks the weights Non-Commercial.
- HyperSwap: FaceFusion's current catalogue marks the weights ResearchRAIL.
- FaceFusion Mobile converted model bundles: the surfaced model catalogue lists mixed licenses, including Non-Commercial and ResearchRAIL assets. Do not import the bundle wholesale.
- A third-party Android implementation is not a substitute for checking each model's license and does not establish compatibility with our MediaTek device.

## Implementation gate

Before enabling the app's Start button, the project must have:

1. A complete, license-reviewed detector + landmark/alignment + identity embedding + GHOST swapper + embedding-converter set.
2. Verified ONNX input/output tensor names, shapes, data types, normalization and preprocessing for every model.
3. A real still-image swap test on Android ARM64 using the app's ONNX Runtime CPU session.
4. Correct face compositing and an output image that differs from the target in the intended face region.
5. A short-video test with bounded frame memory, audio preservation and a playable MP4 output.

Until those gates pass, the app must continue to identify itself as a foundation build and must not claim face swapping works.
