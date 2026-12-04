# FaceFusion Android — Fresh Rebuild

A clean Android project replacing the previous prototype. Media processing is intended to run on-device. The preview branch requests internet access only for first-run model downloads; cached models are intended for later offline inference.

## Current status

This commit is a fresh app foundation, not a completed face-swap engine. It provides:
- Native Android photo and video selection.
- A clean app structure with no remote API or media-upload code.
- An explicit permission/consent reminder before any future processing.
- A GitHub Actions workflow that builds a debug APK.

Face detection, tracking, alignment, model inference, background processing, and MP4 export are not yet integrated. The app intentionally does not pretend that selecting media has performed a face swap.

## Safety

Use only media you own or have permission to edit. Do not create or distribute intimate imagery of anyone without their explicit consent, and never use this app to create sexual imagery involving minors. Any future processing integration must retain effective protections against non-consensual intimate imagery and sexual content involving minors.

## Build

Push to main or run the Build Android APK workflow manually in GitHub Actions. Download the artifact named FaceFusion-Android-debug.

## Device compatibility

The app foundation targets Android 8.0 (API 26) and later. Actual inference performance and supported model backends will depend on the device and the engine added in a later milestone.


## Face-swap engine integration preview (branch: engine-integration-preview)

This branch imports an MIT-licensed Android ONNX face-swap pipeline from
https://github.com/Parasaran-Python/android-face-fusion and wraps it in
`engine/FaceSwapEngine.java`. The pipeline includes SCRFD detection, ArcFace
embeddings, INSwapper inference, alignment, and blending. ONNX Runtime is added
as an Android dependency. The first model initialization requires network
access to download model files; downloaded files are cached in app-private
storage for subsequent offline use.

**Important limitations:** this is an integration preview, not a finished app.
It currently exposes a still-image swap API only. Full-frame-rate decoding, stable face tracking, audio preservation, export, robust background execution, device testing, and memory/performance tuning are not implemented or verified.
The referenced model weights have separate licensing terms from the MIT
source code; upstream describes them as non-commercial research models.
Do not use them commercially or redistribute them unless the applicable
model license expressly permits it.

Use only images of people who have explicitly agreed to this use. The app must
retain safeguards against non-consensual intimate imagery and sexual content
involving minors.


Build validation: this branch is configured to run the Android debug build on pushes to the preview branch.

## Video processing milestone

Added `engine/VideoFrameProcessor.java`. It accepts frames that have already
been decoded by a future Android video decoder, runs the existing local
face-swap engine on each frame in order, reports progress, and supports
cancellation. It returns processed bitmaps to the caller.

This is **not yet end-to-end video face swapping**. The app still needs:
- MediaExtractor/MediaCodec decoding and timestamp handling.
- Stable face tracking across frames (the current frame processor detects
  faces independently through the still-image engine).
- MediaCodec encoding and MediaMuxer export.
- Original-audio passthrough, rotation handling, memory-bounded frame queues,
  and background-work integration.
- Device testing on the target MediaTek phone.

The frame processor currently holds the returned frame list in memory, so it
must not be used on a full-length/high-resolution video until a streaming,
bounded-memory decoder/encoder pipeline replaces that interface.


### Video frame reader preview

Added `engine/VideoFrameReader.java`, which uses Android's
`MediaMetadataRetriever` to sample timestamped frames from a selected video.
It processes one frame at a time and allows a configurable sampling interval
and maximum frame width to reduce memory pressure on lower-end devices.

This is only a **preview sampling reader**: it does not decode every original
frame, track a face between frames, swap the face, encode MP4, or preserve audio.
It is not yet connected to the app interface and is not a finished video
export pipeline. A production implementation still needs a MediaCodec-based
decoder/encoder and MediaMuxer audio/video muxing.


### MP4 audio muxing helper preview

Added `engine/Mp4AudioMuxer.java`. It copies an already-encoded MP4
video track and the original video's audio track into a new MP4 using
Android's `MediaExtractor` and `MediaMuxer`, without re-encoding those
tracks. This is only the final muxing helper: the app still lacks the
frame-accurate MediaCodec decoder, video encoder, timestamp synchronization,
orientation handling, and end-to-end UI/background job integration. It has
not yet been validated on physical devices or with varied source codecs.


### Video face-swap frame processor preview

Added `engine/VideoFaceSwapProcessor.java`, which connects the initialized
on-device still-image swap engine to the sampled video frames from
`VideoFrameReader`. It accepts a source-face bitmap, passes each sampled
frame through the local swap engine, exposes processed-frame and progress
callbacks, and supports cancellation.

This is not yet an end-to-end video export feature. It still samples frames
rather than processing the source video's complete frame stream; there is no
MediaCodec video encoder, no audio/video timestamp synchronization, and no
app UI/background worker integration. Output callbacks must consume or copy
each bitmap immediately. The MP4 muxer helper is separate and expects an
already-encoded video file.


### Sampled MP4 export pipeline (preview)

Added:
- `engine/Mp4VideoEncoder.java`: Android MediaCodec H.264 encoder that accepts processed bitmaps and presentation timestamps and writes a video-only MP4.
- `engine/VideoFaceSwapExport.java`: orchestration helper that loads the source photo, samples target-video frames, runs the local face-swap engine, encodes processed frames, and restores the original audio using `Mp4AudioMuxer`.

Important limitations:
- This is a sampled-frame prototype, not a frame-accurate editor. The default caller must choose a frame interval; a 100 ms interval produces about 10 fps and can look choppy compared with the source.
- Device codec support for flexible YUV input varies. It has not yet been tested on the target Infinix/MediaTek phone.
- The export helper is not connected to the app UI or a foreground background-processing service yet.
- Model initialization still requires downloading large ONNX model files the first time. Inference is intended to run locally after download.
- Output compatibility, audio/video synchronization, memory use, and long-video stability require on-device testing before release.
- Use only media you own or have permission to edit. Protections against non-consensual intimate imagery and sexual imagery involving minors must remain in place.
