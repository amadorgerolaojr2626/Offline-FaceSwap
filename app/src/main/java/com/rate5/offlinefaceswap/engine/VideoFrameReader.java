package com.rate5.offlinefaceswap.engine;

import android.content.Context;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.graphics.Bitmap;

import java.io.IOException;

/**
 * Bounded-memory video frame reader based on Android's MediaMetadataRetriever.
 *
 * This is a preview decoder: it samples frames at a caller-selected interval.
 * It does not preserve every source frame and does not encode an output video.
 * Use a MediaCodec pipeline for frame-accurate production export.
 */
public final class VideoFrameReader implements AutoCloseable {
    public interface FrameCallback {
        /** The callback must finish using the bitmap before it returns. */
        void onFrame(long presentationTimeUs, Bitmap frame) throws Exception;
    }

    public interface ProgressListener {
        void onProgress(long currentTimeUs, long durationUs);
    }

    private final MediaMetadataRetriever retriever = new MediaMetadataRetriever();
    private long durationUs;
    private boolean closed;

    public VideoFrameReader(Context context, Uri videoUri) throws IOException {
        if (context == null || videoUri == null) {
            throw new IllegalArgumentException("Context and video URI are required");
        }
        try {
            retriever.setDataSource(context, videoUri);
            String durationMs = retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_DURATION);
            if (durationMs == null) throw new IOException("Video duration is unavailable");
            durationUs = Long.parseLong(durationMs) * 1000L;
            if (durationUs <= 0) throw new IOException("Video is empty or unreadable");
        } catch (RuntimeException error) {
            close();
            throw new IOException("Unable to open this video", error);
        }
    }

    public long getDurationUs() {
        return durationUs;
    }

    /**
     * Samples one frame every intervalMs milliseconds. A 100 ms interval is
     * approximately 10 frames/second. This is intentionally configurable to
     * limit CPU and memory pressure on lower-end phones.
     */
    public void readFrames(long intervalMs, int maxWidth,
                           FrameCallback callback,
                           ProgressListener progress) throws Exception {
        if (closed) throw new IllegalStateException("Reader is closed");
        if (intervalMs < 40 || intervalMs > 2000) {
            throw new IllegalArgumentException("Frame interval must be 40–2000 ms");
        }
        if (maxWidth < 160 || maxWidth > 1920) {
            throw new IllegalArgumentException("Maximum width must be 160–1920 pixels");
        }
        if (callback == null) throw new IllegalArgumentException("Frame callback is required");

        final long stepUs = intervalMs * 1000L;
        for (long timeUs = 0; timeUs < durationUs; timeUs += stepUs) {
            Bitmap frame = retriever.getFrameAtTime(
                    timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
            if (frame != null) {
                Bitmap output = frame;
                try {
                    if (frame.getWidth() > maxWidth) {
                        int height = Math.max(1,
                                Math.round(frame.getHeight() * (maxWidth /
                                        (float) frame.getWidth())));
                        output = Bitmap.createScaledBitmap(frame, maxWidth, height, true);
                    }
                    callback.onFrame(timeUs, output);
                } finally {
                    if (output != frame && !output.isRecycled()) output.recycle();
                    if (!frame.isRecycled()) frame.recycle();
                }
            }
            if (progress != null) progress.onProgress(timeUs, durationUs);
            if (Thread.currentThread().isInterrupted()) {
                throw new InterruptedException("Video frame reading cancelled");
            }
        }
        if (progress != null) progress.onProgress(durationUs, durationUs);
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            try { retriever.release(); } catch (IOException ignored) { }
        }
    }
}
