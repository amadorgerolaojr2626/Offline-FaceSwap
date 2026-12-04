package com.rate5.offlinefaceswap.engine;

import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;

import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Runs the local still-image swap model on sampled frames from a video.
 *
 * The callback must consume or copy each output bitmap before returning.
 * This produces processed frames only; it does not encode an MP4.
 */
public final class VideoFaceSwapProcessor {
    public interface OutputCallback {
        void onProcessedFrame(long presentationTimeUs, Bitmap swappedFrame) throws Exception;
    }

    public interface ProgressCallback {
        void onProgress(int percent);
    }

    private final FaceSwapEngine engine;
    private final AtomicBoolean cancelled = new AtomicBoolean(false);

    public VideoFaceSwapProcessor(FaceSwapEngine engine) {
        if (engine == null) throw new IllegalArgumentException("Face-swap engine is required");
        this.engine = engine;
    }

    public void cancel() {
        cancelled.set(true);
    }

    public void process(Context context, Uri targetVideo, Bitmap sourceFace,
                        long intervalMs, int maxWidth,
                        OutputCallback output, ProgressCallback progress) throws Exception {
        if (context == null || targetVideo == null || sourceFace == null || output == null) {
            throw new IllegalArgumentException("Video, source face and output callback are required");
        }
        if (!engine.isInitialized()) {
            throw new IllegalStateException("Initialize the face-swap engine before video processing");
        }
        cancelled.set(false);
        // Extract source identity once; do not repeat detector + ArcFace inference on every frame.
        final float[] sourceEmbedding = engine.prepareSourceEmbedding(sourceFace);
        try (VideoFrameReader reader = new VideoFrameReader(context, targetVideo)) {
            final long duration = reader.getDurationUs();
            reader.readFrames(intervalMs, maxWidth, (timeUs, frame) -> {
                if (cancelled.get() || Thread.currentThread().isInterrupted()) {
                    throw new InterruptedException("Video face swap cancelled");
                }
                Bitmap swapped = engine.swapWithEmbedding(frame, sourceEmbedding);
                try {
                    output.onProcessedFrame(timeUs, swapped);
                } finally {
                    if (swapped != null && !swapped.isRecycled()) swapped.recycle();
                }
            }, (timeUs, ignoredDuration) -> {
                if (cancelled.get()) return;
                if (progress != null) {
                    int percent = duration <= 0 ? 100 :
                            (int) Math.min(100, (timeUs * 100L) / duration);
                    progress.onProgress(percent);
                }
            });
        }
    }
}
