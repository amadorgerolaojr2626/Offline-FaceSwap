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
