# Offline FaceSwap Engine Plan

## Current status

The branch now contains a ReSwapper-compatible ONNX pipeline, ML Kit face detection with five-point landmarks and contours, target-face selection, frame processing, MP4 encoding/audio copying, and a foreground processing service. The app requires manual import of the matching model files.

A per-export authorization/safe-use confirmation has been added. It is a user attestation, not an automated consent detector. The branch has passed a GitHub debug build, but actual inference quality, memory use, export reliability, and playback still require testing on the target phone. Do not describe the app as verified until those device tests pass.

## Product requirements

- Process the selected photo, target video, extracted frames, and face data locally on the Android device.
- Do not upload or transmit user media, frames, embeddings, or media-derived metadata.
- Do not add cloud processing, analytics, advertising SDKs, or telemetry.
- Do not add an automatic NSFW-scene classifier or scene-scanning step.
- Include a clear user confirmation that they have permission from the people whose likenesses are used; do not present this as a substitute for consent.
- Keep model downloads separate from media processing. Downloads must use fixed, reviewed HTTPS sources, verify SHA-256 hashes, and never receive media data.
- Once model files are installed, processing must work in airplane mode.

## Model and code licensing review (2026-12-03)

### MobileFSGAN

Repository: https://github.com/HoiM/MobileFSGAN

- The repository code declares the MIT License.
- The paper describes a small mobile face-swap network.
- The repository README describes a training workflow and expects a custom dataset; it does not document a ready-to-use pretrained Android video model.
- Conclusion: useful research reference, not a plug-in engine or ready model for this app.

### FaceFusion Mobile

Repository: https://github.com/AbrahamPaulJ/facefusion-mobile

- The public repository describes a complete offline Android photo/video pipeline with device-specific acceleration.
- The repository metadata currently reports no declared repository license.
- Its documented model set contains components with different terms, including non-commercial and research-restricted weights; the upstream FaceFusion license also has use restrictions.
- Its app includes a blocking content checker.
- Conclusion: do not copy, redistribute, or modify its code or model files without obtaining and reviewing the required permissions. Do not remove its checker or represent its model package as unrestricted.

### InsightFace

Repository: https://github.com/deepinsight/insightface

- The project distinguishes its MIT-licensed code from model weights that are restricted to non-commercial research or require separate licensing.
- Conclusion: do not bundle InsightFace swap or recognition weights until their exact model terms and intended use are confirmed.

## Implementation gates

1. Select a model whose weights can legally be used for this personal app and whose Android runtime format is supported.
2. Record the exact model version, source URL, license, and SHA-256 digest before adding a downloader.
3. Implement local inference and frame processing with bounded memory use.
4. Decode and encode video locally, preserve the original audio track, and support cancellation and progress.
5. Test output quality, crashes, memory use, and airplane-mode operation on the target phone.
6. Build and test the APK only after the actual processing pipeline is connected.

## Do not claim

- Do not call the current prototype a working face-swap app.
- Do not claim that privacy requirements are runtime-enforced until the implementation and network behavior have been inspected and tested.
- Do not claim that model licensing is cleared until the exact model artifacts and terms are reviewed.
