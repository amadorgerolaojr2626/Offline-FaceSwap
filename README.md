# FaceFusion Android — Fresh Rebuild

A clean Android project replacing the previous prototype. The project is designed for fully on-device processing and does not request internet access.

## Current status

This is an in-progress app, not yet a completed face-swap engine. It currently provides:
- Native Android photo and video selection.
- ONNX Runtime Android CPU dependency and a private model-session bootstrap for ARM64-compatible inference.
- A clean app structure with no remote API or media-upload code.
- An explicit permission/consent reminder.
- A GitHub Actions workflow that builds a debug APK.

Face detection, tracking, alignment, actual swap-model inference, compositing, background video processing, and MP4 export are not yet integrated. No licensed model weights are bundled yet. The app intentionally does not pretend that selecting media or opening an inference session has performed a face swap.

See [ENGINE_INTEGRATION.md](ENGINE_INTEGRATION.md) for the implementation milestones and MediaTek-first backend plan. See [MODEL_COMPATIBILITY.md](MODEL_COMPATIBILITY.md) for the current GHOST ONNX candidate review and remaining model-license checks.

## Safety

Use only media you own or have permission to edit. Do not create or distribute intimate imagery of anyone without their explicit consent, and never use this app to create sexual imagery involving minors. Any future processing integration must retain effective protections against non-consensual intimate imagery and sexual content involving minors.

## Build

Push to main or run the Build Android APK workflow manually in GitHub Actions. Download the artifact named FaceFusion-Android-debug.

## Device compatibility

The app foundation targets Android 8.0 (API 26) and later. The first target is ARM64 MediaTek CPU compatibility. Qualcomm-only acceleration will not be assumed. Actual inference performance will be measured only after a real model pipeline is integrated.
