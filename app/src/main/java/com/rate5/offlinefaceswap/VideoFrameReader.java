package com.rate5.offlinefaceswap;

import android.content.ContentResolver;
import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;

import java.io.IOException;

/**
 * Reads target-video metadata and individual frames on-device.
 *
 * Frames are decoded on demand instead of retaining an entire video in RAM,
 * which is important on memory-constrained Android phones. This is a media
 * input component only; it does not detect or replace faces.
 */
public final class VideoFrameReader implements AutoCloseable {
    private final MediaMetadataRetriever retriever;
    private final long durationMs;
    private final int width;
    private final int height;
    private boolean closed;

    private VideoFrameReader(MediaMetadataRetriever retriever, long durationMs,
                             int width, int height) {
        this.retriever = retriever;
        this.durationMs = durationMs;
        this.width = width;
        this.height = height;
    }

    /** Opens a readable video URI selected by the user through Android's picker. */
    public static VideoFrameReader open(Context context, Uri videoUri) throws IOException {
        if (context == null || videoUri == null) {
            throw new IOException("A video must be selected first.");
        }

        ContentResolver resolver = context.getContentResolver();
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        try {
            retriever.setDataSource(context, videoUri);
            long duration = parseLong(
                    retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION));
            int width = parseInt(
                    retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH));
            int height = parseInt(
                    retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT));

            if (duration <= 0 || width <= 0 || height <= 0) {
                throw new IOException("The selected file does not contain readable video.");
            }
            return new VideoFrameReader(retriever, duration, width, height);
        } catch (RuntimeException | IOException error) {
            try {
                retriever.release();
            } catch (RuntimeException | IOException ignored) { }
            if (error instanceof IOException) throw (IOException) error;
            throw new IOException("Could not open the selected video.", error);
        }
    }

    public long getDurationMs() {
        return durationMs;
    }

    public int getWidth() {
        return width;
    }

    public int getHeight() {
        return height;
    }

    /**
     * Decodes one frame at the requested millisecond timestamp.
     * The caller owns the returned Bitmap and must recycle it when finished.
     */
    public Bitmap getFrameAtMs(long timestampMs) throws IOException {
        if (closed) throw new IOException("The video reader is already closed.");
        if (timestampMs < 0 || timestampMs > durationMs) {
            throw new IllegalArgumentException("Frame timestamp is outside the video duration.");
        }
        try {
            Bitmap frame = retriever.getFrameAtTime(
                    timestampMs * 1000L,
                    MediaMetadataRetriever.OPTION_CLOSEST);
            if (frame == null) {
                throw new IOException("Android could not decode a frame at that timestamp.");
            }
            return frame;
        } catch (RuntimeException error) {
            throw new IOException("Could not decode the requested video frame.", error);
        }
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            try {
                retriever.release();
            } catch (IOException ignored) { }
        }
    }

    private static long parseLong(String value) {
        try {
            return value == null ? -1L : Long.parseLong(value);
        } catch (NumberFormatException ignored) {
            return -1L;
        }
    }

    private static int parseInt(String value) {
        try {
            return value == null ? -1 : Integer.parseInt(value);
        } catch (NumberFormatException ignored) {
            return -1;
        }
    }
}
