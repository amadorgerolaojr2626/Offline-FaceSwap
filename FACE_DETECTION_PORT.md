# Face detection development branch

## Scope

This branch is isolated from the existing rollback build. The first safe milestone is an offline face-detection and landmark pipeline for images and video frames.

- Detect faces locally on the Android device.
- Return face bounds, five-point landmarks, and available face contours.
- Keep media and derived face data on-device.
- Preserve the current video selection, preview, processing-service, and export code while the detector is evaluated.
- Do not add a blanket NSFW-scene classifier.
- Do not disable protections intended to prevent non-consensual intimate deepfakes or sexual content involving minors.

## Current implementation

The app currently uses Google ML Kit Face Detection in `LocalFaceDetector.java`. It already requests accurate detection, all available landmarks and contours, and face tracking. The current swap pipeline is a separate ReSwapper-style ONNX implementation; it is not FaceFusion.

## FaceFusion Mobile reuse review

The upstream Android project is https://github.com/AbrahamPaulJ/facefusion-mobile.

Its README describes a full native Android port and says its own author wrote the app, pipeline, geometry, and model conversions. The repository does not declare a clear license for that Android-specific source code. Its model repository lists different licenses for different weights, including GPL-3.0, non-commercial, and research-restricted models. The upstream FaceFusion license also carries use restrictions.

Therefore this project will not copy the mobile app's source files or redistribute its model package without explicit permission and a complete license review. The first milestone will use the existing local detector while a legally compatible detector/model option is evaluated.

## Build status

A GitHub Actions debug build can be triggered by pushing to this branch or manually starting the APK workflow. A successful build only confirms that the current source compiles; it does not establish face-swap quality or prove that a new FaceFusion engine has been integrated.
