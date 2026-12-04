# GHOST Identity Encoder Compatibility Findings

Reviewed: 2026-12-04

## What the upstream pipelines actually use

There are two related but distinct pipelines:

1. The original AI-Forever GHOST PyTorch inference script initializes its own `iresnet100` ArcFace identity encoder and passes that embedding into the GHOST generator. It does not use the FaceFusion `crossface_ghost` converter in that original path.
2. FaceFusion's ONNX GHOST path pairs `ghost_1_256.onnx` with `crossface_ghost.onnx`. FaceFusion extracts a raw 512D embedding using its own ArcFace recognizer (`arcface_w600k_r50`), runs the raw embedding through the converter, then L2-normalizes the converted vector before supplying it to GHOST.

Sources:
- AI-Forever GHOST inference initialization: https://github.com/ai-forever/ghost/blob/main/inference.py
- AI-Forever GHOST inference and identity embedding path: https://github.com/ai-forever/ghost/blob/main/utils/inference/core.py
- FaceFusion GHOST source-embedding preparation and converter path: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- FaceFusion ArcFace recognizer implementation: https://github.com/facefusion/facefusion/blob/master/facefusion/face_recognizer.py

## What this means for this Android app

The current Android code uses AuraFace-v1 (`glintr100.onnx`) as the identity encoder, then feeds its raw 512D output into FaceFusion's `crossface_ghost.onnx` converter.

AuraFace-v1's documented input is an RGB, five-point-aligned 112x112 face normalized with `(pixel - 127.5) / 127.5`; its output is a 512D embedding. The current Java wrapper follows that documented input convention.

However, the AuraFace embedding is not the same model output as FaceFusion's `arcface_w600k_r50` output merely because both are 512D ArcFace-style embeddings. Their learned embedding spaces may differ. The converter's expected source domain must not be assumed compatible with AuraFace.

References:
- AuraFace-v1 model card and model file: https://huggingface.co/fal/AuraFace-v1
- AuraFace-v1 ONNX interface and preprocessing summary: https://huggingface.co/RuiSumida/AuraFace-v1-CoreML
- FaceFusion recognizer details: https://github.com/facefusion/facefusion/blob/master/facefusion/face_recognizer.py

## Decision

- Keep the current AuraFace-to-converter path marked experimental.
- Do not claim that a 512D shape match proves compatibility.
- Do not enable the app's Start button based on compilation or ONNX graph checks.
- The next meaningful test is to run the exact source-face preprocessing, AuraFace inference, converter inference, GHOST inference, and compositing on a real ARM64 Android device using a consenting test subject; inspect the output visually and compare it with a reference produced by the compatible upstream pipeline.
- If the embedding space is incompatible, replace the identity encoder with a properly licensed, technically compatible encoder or use a different model stack. Do not bundle a model with unclear or non-commercial weights.

## Important distinction

The original GHOST PyTorch implementation and the FaceFusion ONNX deployment are not interchangeable model pipelines. The original GHOST encoder checkpoint, FaceFusion's ArcFace recognizer, and AuraFace-v1 must be treated as separate identity encoders until equivalence is demonstrated with numerical and visual tests.


## Follow-up: exact FaceFusion encoder and its model-use restriction

A check of FaceFusion's current source confirms that the GHOST path uses its common face-recognition output, then passes the raw 512D embedding through the GHOST converter and L2-normalizes the converted result. The recognizer is `arcface_w600k_r50`, aligned to the `arcface_112_v2` template and normalized as RGB values `(pixel / 127.5) - 1`.

However, the official InsightFace model-zoo documentation states that its pretrained models are for non-commercial research purposes only. This restriction applies to the pretrained recognition model, even though the InsightFace library code itself is MIT-licensed. Therefore, do not automatically bundle or redistribute `arcface_w600k_r50.onnx` in this app. Its exact license/permission must be resolved for the intended use before adoption.

Sources:
- FaceFusion GHOST model and embedding path: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- FaceFusion recognizer preprocessing: https://github.com/facefusion/facefusion/blob/master/facefusion/face_recognizer.py
- InsightFace official model-zoo usage restriction: https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md
- InsightFace model licensing FAQ: https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md

### Decision update

The technically matching FaceFusion encoder is now identified, but it is **not yet cleared for inclusion** because of its pretrained-model license restriction. Keep AuraFace-to-GHOST marked experimental. The next path is to identify a separately licensed ArcFace-compatible encoder that can lawfully be used with the GHOST converter, or obtain explicit permission for the FaceFusion/InsightFace weights. Do not download or bundle a restricted model just because its ONNX interface matches.


## Follow-up: original GHOST checkpoint provenance and license status (2026-12-04)

The original AI-Forever GHOST inference code instantiates `iresnet100` and loads `arcface_model/backbone.pth`. Its `download_models.sh` points that checkpoint to the historical SberSwap GitHub release asset `arcface/backbone.pth`. The upstream GHOST repository's top-level source license is Apache-2.0, but the download script does not provide a separate license grant or model card for that ArcFace checkpoint. A repository-level Apache-2.0 license alone is not sufficient evidence that every separately hosted pretrained weight has the same license.

The upstream release page identifies an "ArcFace models" release, and the official InsightFace model-zoo documentation states that its pretrained models are for non-commercial research purposes only. The original GHOST checkpoint's exact terms therefore remain unresolved; treat it as **not cleared for bundling or redistribution** until the weight owner provides explicit terms.

This also means there are two different technical questions:
- The original GHOST PyTorch generator expects the embedding produced by its own IResNet-100 checkpoint and the original GHOST preprocessing path.
- FaceFusion's ONNX GHOST deployment uses its own recognizer plus the `crossface_ghost` converter. A model card describing AuraFace as 512D ArcFace-compatible / buffalo_l-compatible does not establish numerical equivalence to the historical GHOST checkpoint or prove compatibility with the converter. It must be tested.

Sources:
- GHOST inference loads `iresnet100` and `backbone.pth`: https://github.com/ai-forever/ghost/blob/main/inference.py
- GHOST model download script points to the SberSwap ArcFace release: https://github.com/ai-forever/ghost/blob/main/download_models.sh
- GHOST releases list a separate ArcFace models release: https://github.com/ai-forever/ghost/releases
- InsightFace model-zoo license statement: https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md
- AuraFace GGUF model card describes its 512D ArcFace / buffalo_l compatibility: https://huggingface.co/cstr/auraface-v1-GGUF

### Decision update

Do not adopt the original `backbone.pth` just because the GHOST repository is Apache-2.0. Keep both the original GHOST ArcFace checkpoint and FaceFusion's InsightFace-derived checkpoint out of the APK until their specific weight permissions are confirmed. Keep AuraFace experimental until embedding compatibility is demonstrated with reference vectors and real image-swap output. No model has been approved for production integration yet.
