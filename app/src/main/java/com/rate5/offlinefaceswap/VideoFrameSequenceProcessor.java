package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.net.Uri;

import ai.onnxruntime.OrtException;

import java.io.IOException;

/**
 * Bounded-memory video frame processing loop.
 *
 * Decodes one frame at a time, downsizes it to a configurable maximum edge,
 * runs the still-frame swap pipeline, and synchronously hands the processed
 * frame plus presentation timestamp to a caller-supplied encoder sink.
 *
 * This class does NOT encode MP4 or preserve audio by itself. The sink must
 * consume/copy the bitmap before returning; the bitmap is recycled immediately
 * after the callback. Audio muxing and final MP4 validation are separate tasks.
 */
public final class VideoFrameSequenceProcessor {
    public static final int DEFAULT_OUTPUT_FPS = 24;
    public static final int DEFAULT_MAX_EDGE = 1280;
    private static final long MAX_DURATION_MS = 30L * 60L * 1000L;

    public interface FrameSink {
        /** presentationTimeUs is the output frame's monotonic presentation timestamp. */
        void onFrame(long presentationTimeUs, Bitmap processedFrame) throws IOException;
    }

    public interface ProgressListener {
        void onProgress(int completedFrames, int totalFrames);
        boolean isCancelled();
    }

    public static final class Result {
        public final int framesProcessed;
        public final int outputFps;
        public final long durationMs;

        private Result(int framesProcessed, int outputFps, long durationMs) {
            this.framesProcessed = framesProcessed;
            this.outputFps = outputFps;
            this.durationMs = durationMs;
        }
    }

    private final Context context;
    private final TargetFrameProcessor frameProcessor;

    public VideoFrameSequenceProcessor(Context context, TargetFrameProcessor frameProcessor) {
        if (context == null || frameProcessor == null) {
            throw new IllegalArgumentException("Context and frame processor are required.");
        }
        this.context = context.getApplicationContext();
        this.frameProcessor = frameProcessor;
    }

    /**
     * Processes at a fixed output rate using one decoded frame at a time.
     * The output is capped at 30 minutes and a 1280-pixel maximum edge by default.
     */
    public Result process(Uri videoUri, float[] sourceIdentity, FrameSink sink,
                          ProgressListener progress) throws IOException, OrtException {
        return process(videoUri, sourceIdentity, sink, progress,
                DEFAULT_OUTPUT_FPS, DEFAULT_MAX_EDGE);
    }

    public Result process(Uri videoUri, float[] sourceIdentity, FrameSink sink,
                          ProgressListener progress, int outputFps, int maxEdge)
            throws IOException, OrtException {
        if (videoUri == null || sink == null || progress == null) {
            throw new IOException("Video, output sink and progress listener are required.");
        }
        if (sourceIdentity == null || sourceIdentity.length != 512) {
            throw new IOException("A prepared 512D source identity is required.");
        }
        if (outputFps < 1 || outputFps > 30 || maxEdge < 256 || maxEdge > 1920) {
            throw new IOException("Unsupported output frame rate or resolution limit.");
        }

        int completed = 0;
        long durationMs;
        try (VideoFrameReader reader = VideoFrameReader.open(context, videoUri)) {
            durationMs = reader.getDurationMs();
            if (durationMs <= 0 || durationMs > MAX_DURATION_MS) {
                throw new IOException("Video duration must be between 1 millisecond and 30 minutes.");
            }
            long frameIntervalUs = 1_000_000L / outputFps;
            long durationUs = durationMs * 1000L;
            int totalFrames = (int) Math.min(Integer.MAX_VALUE,
                    (durationUs + frameIntervalUs - 1L) / frameIntervalUs);

            for (int index = 0; index < totalFrames; index++) {
                if (progress.isCancelled()) {
                    throw new IOException("Video processing was cancelled.");
                }
                long ptsUs = index * frameIntervalUs;
                long timestampMs = ptsUs / 1000L;
                Bitmap decoded = reader.getFrameAtMs(Math.min(timestampMs, durationMs));
                Bitmap working = null;
                Bitmap processed = null;
                try {
                    working = downscale(decoded, maxEdge);
                    processed = frameProcessor.processFrame(working, sourceIdentity);
                    sink.onFrame(ptsUs, processed);
                } finally {
                    if (processed != null && !processed.isRecycled()) processed.recycle();
                    if (working != null && working != decoded && !working.isRecycled()) working.recycle();
                    if (!decoded.isRecycled()) decoded.recycle();
                }
                completed++;
                progress.onProgress(completed, totalFrames);
            }
        }
        return new Result(completed, outputFps, durationMs);
    }

    private static Bitmap downscale(Bitmap source, int maxEdge) throws IOException {
        if (source == null || source.isRecycled()) {
            throw new IOException("Decoded video frame is unavailable.");
        }
        int width = source.getWidth();
        int height = source.getHeight();
        int longest = Math.max(width, height);
        float scale = Math.min(1.0f, maxEdge / (float) longest);
        int targetWidth = Math.max(2, Math.round(width * scale) & ~1);
        int targetHeight = Math.max(2, Math.round(height * scale) & ~1);
        if (targetWidth == width && targetHeight == height) return source;
        Bitmap scaled = Bitmap.createScaledBitmap(source, targetWidth, targetHeight, true);
        if (scaled == null) throw new IOException("Could not resize decoded video frame.");
        return scaled;
    }
}
