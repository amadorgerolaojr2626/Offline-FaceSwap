# Offline FaceSwap

Android app prototype for **local, on-device face replacement**.

## Current implementation

- Select a source face photo and a target video from the device.
- Detect faces locally and let the user select the target face.
- Align faces using five-point landmarks and run the ReSwapper-compatible ONNX inference pipeline.
- Composite processed frames, encode an MP4, and copy the original audio track where available.
- Run video processing in a foreground service so it can continue when the app is minimized.
- Keep imported models and finished videos in app-private storage.
- Require an explicit authorization and safe-use confirmation before each export.

**Important:** A successful GitHub build confirms that the app compiles; it does not prove that the model produces good results or that processing will complete on every phone. The actual swap, memory use, export, and playback still need testing on the target Android device.

## Model files

The app does not bundle model weights. Import the matching files yourself:

1. `reswapper-1019500.onnx` — face-swap generator.
2. `arcface.onnx` — ArcFace identity encoder converted from the matching checkpoint.
3. `emap.npy` — matching 512 x 512 identity-mapping matrix.

See [MODEL_FILES.md](MODEL_FILES.md) and [prepare_models_windows.bat](prepare_models_windows.bat) for the preparation process. The current model repository labels its weights **AGPL-3.0**; review the applicable terms before redistributing model files or modified copies. The app does not redistribute these weights.

## Privacy

Selected photos, videos, extracted frames, embeddings, and exports are intended to remain on the phone. The app manifest does not request the Android internet permission. Model preparation is a separate manual download step; it does not use personal media.

See [PRIVACY.md](PRIVACY.md) for implementation and release checks.

## Responsible use

Use only likenesses you have permission to use. Do not create non-consensual intimate imagery, sexual content involving anyone under 18, or deceptive impersonations. The confirmation shown before each export is a user attestation, **not** an automated consent detector.

## Build an APK

GitHub Actions builds a debug APK when code is pushed to `feature/facefusion-engine-port` or when manually started from the Actions tab. Download the artifact named `Offline-FaceSwap-debug`.
