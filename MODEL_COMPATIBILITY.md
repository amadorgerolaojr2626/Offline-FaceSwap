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


## Android integration findings (2026-12-04 follow-up)

The original AI-Forever GHOST repository is an Apache-2.0 Python/PyTorch reference implementation, but it is not a ready-made Android ONNX package. Its published inference script initializes multiple separate components: the GHOST generator, an ArcFace iresnet100 identity encoder, a face-cropping detector, and a 106-point landmark model. Its example uses CUDA/PyTorch, so that script cannot simply be copied into this Java/ONNX Android app.

The ONNX files listed in FaceFusion's model catalogue are a distinct deployment route. FaceFusion specifies ghost_1_256.onnx (or variants) plus crossface_ghost.onnx, with a 256x256 swapper input, arcface_112_v1 alignment template, and RGB normalization from [0,1] to [-1,1] (mean/std 0.5). The exact converter filename matters: FaceFusion's current catalogue uses crossface_ghost.onnx. Do not substitute similarly named converter files from unrelated forks without verifying hashes, tensor contracts and provenance.

### Remaining blockers before implementation

- Identify a redistributable ArcFace-compatible identity encoder whose weights and training-data terms are clear. The GHOST repository's arcface_model/backbone.pth is a PyTorch checkpoint; its presence in the repo does not by itself establish that the weights can be bundled or converted for this app.
- Verify the detector and landmark weights independently. A detector-only SCRFD export does not supply the five-point alignment landmarks required by the FaceFusion arcface_112_v1 template.
- Obtain the actual ONNX model files from a trusted, license-compatible source; record SHA-256 hashes and verify their input/output names, shapes and types before wiring inference.
- Test all models on ARM64 Android with ONNX Runtime CPU. Desktop model metadata is not proof of mobile compatibility, memory fit or acceptable speed.

### Sources checked

- AI-Forever GHOST inference entry point: https://github.com/ai-forever/ghost/blob/main/inference.py
- AI-Forever GHOST inference pipeline: https://github.com/ai-forever/ghost/blob/main/utils/inference/core.py
- FaceFusion's current GHOST model metadata and model pair: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- AI-Forever GHOST repository and Apache-2.0 license: https://github.com/ai-forever/ghost

### Additional permissive model candidates to evaluate

Two independently licensed candidates may close part of the missing recognition/detection stack, but neither is yet validated as compatible with the GHOST converter:

- OpenCV Zoo YuNet face detector: MIT-licensed model with face boxes and five facial keypoints. Those five points are suitable in principle for ArcFace-style alignment. Confirm the exact model card/license and test keypoint ordering and coordinate transforms before use. Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- AuraFace-v1 ONNX recognition export: Apache-2.0, 512-dimensional recognition output and ArcFace-5 aligned 112x112 RGB input. This is a stronger candidate than SFace's 128-dimensional embedding because GHOST's original identity encoder is iresnet100/512D. However, matching vector width alone does not prove embedding-space compatibility with crossface_ghost; run paired embedding/converter validation before adoption. Source: https://huggingface.co/imagent/auraface-onnx

Do not bundle either model until its upstream license text, file hash, model card, preprocessing contract and output tensor are captured in the app's third-party notices and tested. This is a candidate stack, not an approved integration.

### Primary lightweight detector candidate: YuNet

Follow-up verification found that OpenCV Zoo's YuNet model has its own MIT license file, and its model documentation describes a lightweight detector. YuNet outputs a face box plus five keypoints (eyes, nose and mouth corners), so it is a more direct fit for the five-point ArcFace alignment stage than the SCRFD lead above. The official OpenCV Zoo model card and model-specific license must be treated as the source of truth. This is still a candidate; the exact ONNX export, input tensor, output decoding and Android CPU performance must be tested.

Official references:
- YuNet model card: https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/README.md
- YuNet model-specific MIT license: https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE

### AuraFace candidate: license verified, GHOST compatibility NOT verified

The AuraFace-v1 repository publishes an Apache-2.0 LICENSE.md and an ONNX 512-dimensional ArcFace-style recognition model. This verifies the upstream model's stated license, but it does not prove compatibility with GHOST's crossface_ghost converter. The converter was trained for a particular embedding distribution; identical 512-dimensional output size is insufficient evidence. Treat AuraFace as experimental until its embeddings are passed through the exact converter and the generated swap is evaluated on consented test images. Do not bundle the other InsightFace-derived detector/landmark files from the same model repository: their licensing must be assessed separately.

Official references:
- AuraFace model files and license declaration: https://huggingface.co/fal/AuraFace-v1/tree/main
- AuraFace Apache-2.0 license text: https://huggingface.co/fal/AuraFace-v1/blob/main/LICENSE.md
- AuraFace model card: https://huggingface.co/fal/AuraFace-v1

### Verified status versus assumptions

- YuNet model-specific MIT license: verified from the official OpenCV Zoo model directory.
- AuraFace-v1 Apache-2.0 license: verified from its upstream model repository.
- GHOST + AuraFace embedding compatibility: unverified; must not be described as compatible yet.
- YuNet Android integration and inference performance: unverified.
- No model weights have been downloaded, bundled or run in this Android project yet.

## Implementation gate

Before enabling the app's Start button, the project must have:

1. A complete, license-reviewed detector + landmark/alignment + identity embedding + GHOST swapper + embedding-converter set.
2. Verified ONNX input/output tensor names, shapes, data types, normalization and preprocessing for every model.
3. A real still-image swap test on Android ARM64 using the app's ONNX Runtime CPU session.
4. Correct face compositing and an output image that differs from the target in the intended face region.
5. A short-video test with bounded frame memory, audio preservation and a playable MP4 output.

Until those gates pass, the app must continue to identify itself as a foundation build and must not claim face swapping works.


## Automated ONNX asset validation result (2026-12-04)

The repository's validation workflow completed successfully on commit `a7e0788884641f182a6a58617ae1532ebe559d5c` (run 47282913288). All four files passed their pinned SHA-256 checks and ONNX graph checker.

| Model | Inputs | Outputs |
|---|---|---|
| YuNet | `input`: float32 [1,3,640,640] | `cls_8/16/32`: [1,6400/1600/400,1]; `obj_8/16/32`: same; `bbox_8/16/32`: [1,6400/1600/400,4]; `kps_8/16/32`: [1,6400/1600/400,10] |
| AuraFace | `data`: float32 [N,3,112,112] | `1333`: float32 [1,512] |
| GHOST | `target`: float32 [1,3,256,256]; `source`: float32 [1,512] | `0`: float32 [1,3,256,256], plus intermediate feature maps |
| GHOST converter | `input`: float32 [1,512] | `output`: float32 [1,512] |

This validates file integrity and graph structure only. It does not validate color order, normalization, YuNet decoding, AuraFace-to-GHOST embedding compatibility, Android ARM64 execution, or output quality. The next gate is a numerical and visual single-image test using exact preprocessing, followed by mobile CPU profiling. GHOST (about 515 MB) plus AuraFace (about 261 MB) also make storage and peak memory a major device constraint.

Validation run: https://github.com/amadorgerolaojr2626/Offline-FaceSwap/actions/runs/47282913288


## Android Java pipeline progress (2026-12-04, experimental)

The following Java components have now been added to the repository:

- `YuNetFaceDetector`: ONNX Runtime YuNet inference and five-point landmarks.
- `FaceAligner`: similarity alignment to 112x112 identity and 256x256 GHOST templates.
- `AuraFaceEmbedder`: experimental 112x112 RGB normalization and 512D output extraction.
- `GhostEmbeddingConverter`: experimental crossface_ghost inference and L2 normalization.
- `GhostFaceSwapper`: experimental 256x256 GHOST inference wrapper.
- `SourceIdentityPipeline`: source-photo detection, alignment, identity extraction and conversion.
- `FaceCompositor`: inverse similarity warp and soft radial alpha mask.
- `TargetFrameProcessor`: one-frame target detection, GHOST inference and compositing.

The Android build for the GHOST inference wrapper passed on run 47283689830. Builds for the new compositing and target-frame classes are being checked in runs 47283934119, 47283947010 and 47283961459.

**These classes are integration code, not a verified working swap.** The app has not yet run the models on an Android device, AuraFace-to-GHOST compatibility remains unproven, and the single-frame output has not been visually evaluated. No video encoder, audio remux, model installer, or complete UI execution flow has been delivered. Keep the Start button disabled until the implementation gate above passes.


### Bounded-memory video frame loop (2026-12-04)

Added `VideoFrameSequenceProcessor.java`. It opens the selected video through `VideoFrameReader`, processes one frame at a time through `TargetFrameProcessor`, uses a fixed presentation timestamp schedule (default 24 fps), downsizes large frames to a 1280-pixel maximum edge, recycles each decoded/processed bitmap after the synchronous sink callback, reports progress, and supports cancellation. Input duration is capped at 30 minutes.

This is a frame-processing producer only. It does not yet provide a MediaCodec MP4 encoder, audio-track remuxing, output file creation, or playback validation. A future encoder sink must synchronously consume/copy each bitmap before callback return. Do not advertise video export as available until MP4 encoding, audio preservation and end-to-end playback have passed.


### MP4 export stages (2026-12-04, experimental)

Added two more Java components:

- `VideoMp4Encoder.java`: MediaCodec AVC/H.264 encoder sink intended to accept processed frames and write a temporary video-only MP4.
- `Mp4AudioRemuxer.java`: MediaExtractor/MediaMuxer stage intended to copy the original AAC audio samples into a final MP4 alongside the processed video, without re-encoding audio.

Important limitations:
- These components have not yet been confirmed by an Android build or run on a physical device.
- Audio remux currently accepts AAC audio only. It fails explicitly for other audio codecs rather than silently dropping or transcoding them.
- The video encoder's flexible-YUV input handling, frame timestamps, codec behavior and final MP4 playback must be tested on the target MediaTek Android device.
- The audio remuxer must be tested with videos containing AAC audio, no audio, variable frame rates, rotation metadata and differing audio/video durations.
- These classes are not yet connected to the app's UI or a complete background processing job.
- No claim of successful face swapping or finished video export is warranted until a real source-photo + target-video run produces a playable final MP4 with expected audio.

Keep the Start button disabled. Build success alone does not satisfy the still-image inference, visual quality, audio sync or end-to-end export gates.


### Connected export coordinator (2026-12-04, experimental)

Added `VideoExportPipeline.java` to coordinate the existing frame processor, H.264 encoder and AAC audio remuxer. It creates a temporary video-only MP4, finalizes that MP4 before the remux stage reads it, then writes the final output file. Frames without a detected face are passed through unchanged so ordinary no-face frames do not abort the entire export. Output dimensions are rounded down to even values for H.264 compatibility.

This is code integration only. The Android build for the coordinator has not yet been confirmed, and no device-level test has been run. Codec-specific YUV input handling, AAC timestamp sync, orientation behavior, memory pressure and actual playback remain unverified. The app UI is not yet wired to call the coordinator. Keep the Start action disabled until model inference and the complete export path pass on-device tests.
