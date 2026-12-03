# Privacy and network policy

## Media privacy guarantee

The app must process selected face photos and target videos on the Android device. It must never upload, transmit, sync, or share those media files or extracted video frames to any server.

## Permitted network use

The only planned network use is downloading the app's required AI model files from explicitly configured HTTPS model-hosting URLs. Model downloads must not include user photos, videos, frames, face embeddings, filenames, or other media-derived data.

## Engineering requirements

- Do not add analytics, advertising SDKs, crash-reporting uploads, cloud processing, or telemetry.
- Do not add any media upload endpoint or HTTP request that reads from a selected media URI.
- Keep media processing local using Android content URIs and app-private temporary files.
- Restrict model downloads to fixed, reviewed HTTPS URLs and verify model file integrity before loading.
- If model downloading is unavailable, allow the user to transfer model files locally; do not send media as a fallback.
- Explain clearly in the UI that model downloads require internet, while face swapping itself runs offline.

## Release checklist

- Inspect the merged manifest and dependencies for unexpected INTERNET permissions or network SDKs.
- Review every network call: it must be model-download-only.
- Confirm the video pipeline reads and writes only local device storage.
- Test airplane-mode processing after model installation.
