package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;

import com.google.android.gms.tasks.Tasks;

import java.io.File;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/** Processes video locally and follows the face explicitly selected by the user. */
public final class VideoFrameProcessor {
    public interface Listener {
        void onProgress(int completedFrames, int totalFrames);
        void onFrame(long presentationTimeUs, Bitmap frame) throws Exception;
        default void onDiagnostic(String summary) { }
    }

    private final Context appContext;
    private final AtomicBoolean cancelled = new AtomicBoolean(false);

    public VideoFrameProcessor(Context context) { appContext = context.getApplicationContext(); }
    public void cancel() { cancelled.set(true); }

    public int process(Uri sourcePhoto, Uri targetVideo, float[] selectedFaceBox, long selectedFaceTimeUs,
                       File arcFaceModel, File swapModel, File emapFile, Listener listener) throws Exception {
        if (sourcePhoto == null || targetVideo == null || listener == null
                || selectedFaceBox == null || selectedFaceBox.length != 4) {
            throw new IllegalArgumentException("A source photo, target video, selected target face, and frame listener are required.");
        }
        for (float value : selectedFaceBox) {
            if (!Float.isFinite(value) || value < 0f || value > 1f) {
                throw new IllegalArgumentException("The selected face position is invalid. Please select the face again.");
            }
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
        int swappedFrames = 0;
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
            float processingFps = Math.max(1f, Math.min(15f, sourceFps));
            long intervalUs = Math.max(1L, Math.round(1_000_000d / processingFps));
            int totalFrames = (int) Math.min(Integer.MAX_VALUE,
                    (durationMs * 1000L + intervalUs - 1) / intervalUs);

            List<LocalFaceDetector.Detection> sourceFaces = Tasks.await(detector.detect(sourceBitmap));
            LocalFaceDetector.Detection sourceFace = null;
            for (LocalFaceDetector.Detection candidate : sourceFaces) {
                if (candidate.fivePointLandmarks != null) { sourceFace = candidate; break; }
            }
            if (sourceFace == null) {
                throw new IllegalStateException("No complete five-point face was found in the source photo.");
            }

            long anchorTimeUs = Math.max(0L, Math.min(selectedFaceTimeUs, durationMs * 1000L - 1L));
            float[] startBox = trackSelectedFaceBackToStart(
                    retriever, detector, selectedFaceBox, anchorTimeUs, intervalUs);
            try (LocalFaceSwapSession session = new LocalFaceSwapSession(
                    sourceBitmap, sourceFace.fivePointLandmarks, arcFaceModel, swapModel, emapFile)) {
                float[] lastBox = startBox;
                boolean selectionMatched = startBox != null;
                boolean anchorMatched = false;
                boolean diagnosticSent = false;
                for (long timeUs = 0; timeUs < durationMs * 1000L; timeUs += intervalUs) {
                    if (cancelled.get()) break;
                    Bitmap decoded = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
                    if (decoded == null) continue;
                    Bitmap output = decoded;
                    try {
                        // Track backward from the user's selected preview frame, then process forward
                        // from the beginning so the selected person is not intentionally skipped.
                        if (lastBox != null || timeUs >= anchorTimeUs) {
                            List<LocalFaceDetector.Detection> faces = Tasks.await(detector.detect(decoded));
                            boolean atOrAfterAnchor = timeUs >= anchorTimeUs;
                            // Re-acquire against the exact user-selected preview box at/after
                            // the anchor. Backward tracking can drift; never let that stale box
                            // silently prevent the selected face from being swapped.
                            float[] referenceBox = atOrAfterAnchor && !anchorMatched
                                    ? selectedFaceBox
                                    : (lastBox == null ? selectedFaceBox : lastBox);
                            boolean initialMatch = atOrAfterAnchor && !anchorMatched
                                    || !selectionMatched;
                            LocalFaceDetector.Detection selected = chooseSelectedFace(
                                    faces, referenceBox, decoded.getWidth(), decoded.getHeight(), initialMatch);
                            if (selected != null) {
                                output = session.processFrame(decoded, selected.fivePointLandmarks, selected.faceContour);
                                swappedFrames++;
                                if (!diagnosticSent) {
                                    listener.onDiagnostic(session.getLastFaceDiagnostic());
                                    diagnosticSent = true;
                                }
                                if (atOrAfterAnchor) anchorMatched = true;
                                lastBox = new float[] {
                                        selected.bounds.left / (float) decoded.getWidth(),
                                        selected.bounds.top / (float) decoded.getHeight(),
                                        selected.bounds.right / (float) decoded.getWidth(),
                                        selected.bounds.bottom / (float) decoded.getHeight()
                                };
                                selectionMatched = true;
                            } else if (timeUs < anchorTimeUs) {
                                lastBox = null;
                                selectionMatched = false;
                            }
                        }
                        listener.onFrame(timeUs, output);
                        processed++;
                        listener.onProgress(processed, totalFrames);
                    } finally {
                        if (output != decoded && !output.isRecycled()) output.recycle();
                        if (!decoded.isRecycled()) decoded.recycle();
                    }
                }
            }
            if (!cancelled.get() && swappedFrames == 0) {
                throw new IllegalStateException(
                        "No video frames were face-swapped. The selected face could not be tracked in the video, so an unchanged video was not saved. Try selecting the face again or use a clearer video.");
            }
            return processed;
        } finally {
            sourceBitmap.recycle();
            detector.close();
            try { retriever.release(); } catch (Exception ignored) { }
        }
    }

    /**
     * Walks backward from the exact preview timestamp to estimate the selected face's
     * bounding box at the start of the clip. This lets the forward export include
     * frames before the preview frame without guessing a different person's identity.
     */
    private static float[] trackSelectedFaceBackToStart(
            MediaMetadataRetriever retriever, LocalFaceDetector detector,
            float[] selectedBox, long anchorTimeUs, long intervalUs) throws Exception {
        float[] lastBox = selectedBox.clone();
        long timeUs = anchorTimeUs;
        while (timeUs >= 0L) {
            Bitmap frame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
            if (frame != null) {
                try {
                    List<LocalFaceDetector.Detection> faces = Tasks.await(detector.detect(frame));
                    LocalFaceDetector.Detection match = chooseSelectedFace(
                            faces, lastBox, frame.getWidth(), frame.getHeight(), timeUs == anchorTimeUs);
                    if (match != null) {
                        lastBox = new float[] {
                                match.bounds.left / (float) frame.getWidth(),
                                match.bounds.top / (float) frame.getHeight(),
                                match.bounds.right / (float) frame.getWidth(),
                                match.bounds.bottom / (float) frame.getHeight()
                        };
                    } else if (timeUs == 0L) {
                        return null;
                    }
                } finally {
                    if (!frame.isRecycled()) frame.recycle();
                }
            }
            if (timeUs == 0L) break;
            timeUs = Math.max(0L, timeUs - intervalUs);
        }
        return lastBox;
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
}
