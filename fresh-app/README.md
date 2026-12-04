# Offline FaceSwap — Fresh Android App

This is a clean Android application implementation in the `fresh-app/` directory. It does not import, fork, or copy FaceFusion source code.

## Product requirements
- Android app; process media locally on-device.
- Video input and MP4 output.
- No cloud upload and no NSFW feature.
- Explicit source-face and target-video selection.
- Show progress, cancellation, and clear failure states.

## Architecture
- Kotlin Android application and Android system media pickers.
- A replaceable on-device inference interface.
- Frame decoding/encoding kept separate from face detection, identity embedding, face synthesis, and compositing.
- Model files are packaged or imported locally; no network model download at runtime.

## Important status
This is the clean application foundation, not a completed face-swap engine. Actual identity replacement requires compatible, licensed model weights and a tested on-device inference pipeline. The app must not report a successful swap until a real output MP4 has been written and validated.

## Build
Open this directory as an Android Gradle project in Android Studio and build the debug variant. The GitHub Actions workflow builds it on pushes and pull requests.
