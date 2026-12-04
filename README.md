# FaceFusion Android — Fresh Rebuild

A clean Android project replacing the previous prototype. The project is designed for fully on-device processing and does not request internet access.

## Current status

This commit is a fresh app foundation, not a completed face-swap engine. It provides:
- Native Android photo and video selection.
- A clean app structure with no remote API or media-upload code.
- An explicit permission/consent reminder before any future processing.
- A GitHub Actions workflow that builds a debug APK.

Face detection, tracking, alignment, model inference, background processing, and MP4 export are not yet integrated. The app intentionally does not pretend that selecting media has performed a face swap.

See [ENGINE_INTEGRATION.md](ENGINE_INTEGRATION.md) for the implementation milestones, MediaTek-first backend plan, and model/code licensing review.

## Safety

Use only media you own or have permission to edit. Do not create or distribute intimate imagery of anyone without their explicit consent, and never use this app to create sexual imagery involving minors. Any future processing integration must retain effective protections against non-consensual intimate imagery and sexual content involving minors.

## Build

Push to main or run the Build Android APK workflow manually in GitHub Actions. Download the artifact named FaceFusion-Android-debug.

## Device compatibility

The app foundation targets Android 8.0 (API 26) and later. The first target is ARM64 MediaTek CPU compatibility. Qualcomm-only acceleration will not be assumed. Actual inference performance will be measured only after a real model pipeline is integrated.
