# Offline FaceSwap

Android starter project for an offline video face-swap app.

## Current prototype
- Select a source face photo from the device.
- Select a target video from the device.
- The app requests no internet permission and does not upload selected media.
- The AI face-swap processing engine is not implemented in this starter build yet.

## Build an APK
GitHub Actions builds a debug APK when code is pushed to `main`, or when manually started from the Actions tab. Download the artifact named `Offline-FaceSwap-debug`.

## Next milestone
Integrate on-device face detection, tracking, alignment, and face-swap inference, then add preview and MP4 export. Use only face images and videos you have permission to edit.
