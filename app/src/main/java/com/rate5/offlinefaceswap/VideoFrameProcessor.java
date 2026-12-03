package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.PointF;
import android.media.MediaMetadataRetriever;
import android.net.Uri;

import com.google.android.gms.tasks.Tasks;

import java.io.File;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Decodes a selected video at a bounded frame rate and runs the local face
 * swap session on each decoded frame. Frames are delivered one at a time;
 * the consumer must write/encode them before returning from onFrame().
 *
 * Audio muxing and MP4 encoding are intentionally handled by the next stage.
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

    public int process(Uri sourcePhoto, Uri targetVideo, File arcFaceModel,
                       File swapModel, File emapFile, Listener listener) throws Exception {
        if (sourcePhoto == null || targetVideo == null || listener == null) {
            throw new IllegalArgumentException("A source photo, target video, and frame listener are required.");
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
            // Limit inference to 15 fps on mobile; the encoder stage can duplicate
            // frames to preserve the source presentation rate.
            float processingFps = Math.max(1f, Math.min(15f, sourceFps));
            long intervalUs = Math.max(1L, Math.round(1_000_000d / processingFps));
            int totalFrames = (int) Math.min(Integer.MAX_VALUE, (durationMs * 1000L + intervalUs - 1) / intervalUs);

            List<LocalFaceDetector.Detection> sourceFaces = Tasks.await(detector.detect(sourceBitmap));
            if (sourceFaces.isEmpty() || sourceFaces.get(0).fivePointLandmarks == null) {
                throw new IllegalStateException("No complete five-point face was found in the source photo.");
            }

            try (LocalFaceSwapSession session = new LocalFaceSwapSession(
                    sourceBitmap, sourceFaces.get(0).fivePointLandmarks,
                    arcFaceModel, swapModel, emapFile)) {
                PointF previousCenter = null;
                for (long timeUs = 0; timeUs < durationMs * 1000L; timeUs += intervalUs) {
                    if (cancelled.get()) break;
                    Bitmap decoded = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
                    if (decoded == null) continue;

                    Bitmap output = decoded;
                    try {
                        List<LocalFaceDetector.Detection> faces = Tasks.await(detector.detect(decoded));
                        LocalFaceDetector.Detection selected = chooseTrackedFace(faces, previousCenter);
                        if (selected != null && selected.fivePointLandmarks != null) {
                            PointF center = new PointF(selected.bounds.centerX(), selected.bounds.centerY());
                            previousCenter = center;
                            output = session.processFrame(decoded, selected.fivePointLandmarks);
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
            return processed;
        } finally {
            sourceBitmap.recycle();
            detector.close();
            try { retriever.release(); } catch (Exception ignored) { }
        }
    }

    private static LocalFaceDetector.Detection chooseTrackedFace(
            List<LocalFaceDetector.Detection> faces, PointF previousCenter) {
        LocalFaceDetector.Detection best = null;
        double bestDistance = Double.MAX_VALUE;
        for (LocalFaceDetector.Detection face : faces) {
            if (face.fivePointLandmarks == null) continue;
            double distance = previousCenter == null ? -face.bounds.width() * (double) face.bounds.height()
                    : Math.hypot(face.bounds.centerX() - previousCenter.x, face.bounds.centerY() - previousCenter.y);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = face;
            }
        }
        return best;
    }
}
