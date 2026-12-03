package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;

import com.google.android.gms.tasks.Tasks;

import java.io.File;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Decodes video frames and runs local face replacement. ML Kit tracking IDs
 * are locked to the initially selected track; if that track disappears, the
 * processor leaves the frame unchanged rather than swapping another person.
 */
public final class VideoFrameProcessor {
    public interface Listener {
        void onProgress(int completedFrames, int totalFrames);
        void onFrame(long presentationTimeUs, Bitmap frame) throws Exception;
    }

    private final Context appContext;
    private final AtomicBoolean cancelled = new AtomicBoolean(false);

    public VideoFrameProcessor(Context context) {
        appContext = context.getApplicationContext();
    }

    public void cancel() {
        cancelled.set(true);
    }

    public int process(Uri sourcePhoto, Uri targetVideo, float[] selectedFaceBox, long selectedFaceTimeUs,
                       File arcFaceModel, File swapModel, File emapFile, Listener listener) throws Exception {
        if (sourcePhoto == null || targetVideo == null || listener == null || selectedFaceBox == null || selectedFaceBox.length != 4) {
            throw new IllegalArgumentException("A source photo, target video, selected target face, and frame listener are required.");
        }

        Bitmap sourceBitmap;
        try (java.io.InputStream input = appContext.getContentResolver().openInputStream(sourcePhoto)) {
            if (input == null) throw new IllegalStateException("Cannot open the selected source photo.");
            sourceBitmap = android.graphics.BitmapFactory.decodeStream(input);
        }
        if (sourceBitmap == null) throw new IllegalStateException("The source photo could not be decoded.");

        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        LocalFaceDetector detector = new LocalFaceDetector();
        int processed = 0;
        try {
            retriever.setDataSource(appContext, targetVideo);
            String durationValue = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            long durationMs = durationValue == null ? 0 : Long.parseLong(durationValue);
            if (durationMs <= 0) throw new IllegalStateException("Could not read the video duration.");

            String frameRateValue = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE);
            float sourceFps = 30f;
            if (frameRateValue != null) {
                try {
                    float parsed = Float.parseFloat(frameRateValue);
                    if (Float.isFinite(parsed) && parsed >= 1f && parsed <= 120f) sourceFps = parsed;
                } catch (NumberFormatException ignored) { }
            }
            // Keep expensive model inference bounded on mobile; target expressions
            // are taken from each original frame supplied to the generator.
            float processingFps = Math.max(1f, Math.min(15f, sourceFps));
            long intervalUs = Math.max(1L, Math.round(1_000_000d / processingFps));
            int totalFrames = (int) Math.min(Integer.MAX_VALUE,
                    (durationMs * 1000L + intervalUs - 1) / intervalUs);

            List<LocalFaceDetector.Detection> sourceFaces = Tasks.await(detector.detect(sourceBitmap));
            if (sourceFaces.isEmpty() || sourceFaces.get(0).fivePointLandmarks == null) {
                throw new IllegalStateException("No complete five-point face was found in the source photo.");
            }

            try (LocalFaceSwapSession session = new LocalFaceSwapSession(
                    sourceBitmap, sourceFaces.get(0).fivePointLandmarks,
                    arcFaceModel, swapModel, emapFile)) {
                float[] lastBox = null;
                boolean selectionMatched = false;
                for (long timeUs = 0; timeUs < durationMs * 1000L; timeUs += intervalUs) {
                    if (cancelled.get()) break;
                    Bitmap decoded = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
                    if (decoded == null) continue;

                    Bitmap output = decoded;
                    try {
                        if (timeUs >= selectedFaceTimeUs) {
                            List<LocalFaceDetector.Detection> faces = Tasks.await(detector.detect(decoded));
                            LocalFaceDetector.Detection selected = chooseSelectedFace(
                                    faces, lastBox == null ? selectedFaceBox : lastBox,
                                    decoded.getWidth(), decoded.getHeight(), !selectionMatched);
                            if (selected != null && selected.fivePointLandmarks != null) {
                                output = session.processFrame(decoded, selected.fivePointLandmarks, selected.faceContour);
                                lastBox = new float[] {
                                        selected.bounds.left / (float) decoded.getWidth(),
                                        selected.bounds.top / (float) decoded.getHeight(),
                                        selected.bounds.right / (float) decoded.getWidth(),
                                        selected.bounds.bottom / (float) decoded.getHeight()
                                };
                                selectionMatched = true;
                            }
                        }
                        // Frames before the chosen preview time remain unchanged. If
                        // the selected face is lost, do not switch to another person.
                        listener.onFrame(timeUs, output);
                        processed++;
                        listener.onProgress(processed, totalFrames);
                    } finally {
                        if (output != decoded && !output.isRecycled()) output.recycle();
                        if (!decoded.isRecycled()) decoded.recycle();
                    }
                }
            }
            return processed;
        } finally {
            sourceBitmap.recycle();
            detector.close();
            try { retriever.release(); } catch (Exception ignored) { }
        }
    }

    private static LocalFaceDetector.Detection chooseInitialFace(
            List<LocalFaceDetector.Detection> faces) {
        LocalFaceDetector.Detection best = null;
        long bestArea = -1;
        for (LocalFaceDetector.Detection face : faces) {
            if (face.fivePointLandmarks == null || face.trackingId < 0) continue;
            long area = (long) face.bounds.width() * face.bounds.height();
            if (area > bestArea) {
                bestArea = area;
                best = face;
            }
        }
        return best;
    }

    private static LocalFaceDetector.Detection findTrack(
            List<LocalFaceDetector.Detection> faces, Integer lockedTrackId) {
        if (lockedTrackId == null) return null;
        for (LocalFaceDetector.Detection face : faces) {
            if (face.trackingId == lockedTrackId && face.fivePointLandmarks != null) return face;
        }
        return null;
    }
}
    private static LocalFaceDetector.Detection chooseSelectedFace(
            List<LocalFaceDetector.Detection> faces, float[] reference,
            int frameWidth, int frameHeight, boolean initial) {
        LocalFaceDetector.Detection best = null;
        float bestScore = Float.MAX_VALUE;
        float refCx = (reference[0] + reference[2]) * 0.5f;
        float refCy = (reference[1] + reference[3]) * 0.5f;
        float refW = Math.max(0.001f, reference[2] - reference[0]);
        float refH = Math.max(0.001f, reference[3] - reference[1]);
        for (LocalFaceDetector.Detection face : faces) {
            if (face.fivePointLandmarks == null) continue;
            float l = face.bounds.left / (float) frameWidth;
            float t = face.bounds.top / (float) frameHeight;
            float r = face.bounds.right / (float) frameWidth;
            float b = face.bounds.bottom / (float) frameHeight;
            float cx = (l + r) * 0.5f, cy = (t + b) * 0.5f;
            float dx = cx - refCx, dy = cy - refCy;
            float distance = (float) Math.sqrt(dx * dx + dy * dy);
            float sizePenalty = Math.abs((r - l) - refW) + Math.abs((b - t) - refH);
            float score = distance + sizePenalty * 0.25f;
            float iou = intersectionOverUnion(reference, new float[] {l, t, r, b});
            if (initial && iou < 0.02f && distance > 0.12f) continue;
            float maxDistance = initial ? 0.12f : Math.max(0.08f, Math.max(refW, refH) * 1.4f);
            if (!initial && distance > maxDistance) continue;
            if (score < bestScore) { bestScore = score; best = face; }
        }
        return best;
    }

    private static float intersectionOverUnion(float[] a, float[] b) {
        float left = Math.max(a[0], b[0]), top = Math.max(a[1], b[1]);
        float right = Math.min(a[2], b[2]), bottom = Math.min(a[3], b[3]);
        float intersection = Math.max(0f, right - left) * Math.max(0f, bottom - top);
        float areaA = Math.max(0f, a[2] - a[0]) * Math.max(0f, a[3] - a[1]);
        float areaB = Math.max(0f, b[2] - b[0]) * Math.max(0f, b[3] - b[1]);
        float union = areaA + areaB - intersection;
        return union <= 0f ? 0f : intersection / union;
    }

