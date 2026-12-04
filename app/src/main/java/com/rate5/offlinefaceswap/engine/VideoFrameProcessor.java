package com.rate5.offlinefaceswap.engine;

import android.graphics.Bitmap;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Applies the existing on-device still-image engine to decoded video frames.
 *
 * This class deliberately does not decode or encode media. A MediaCodec-based
 * video pipeline must supply decoded frames and mux the returned frames with
 * the original audio. Call process() on a worker thread.
 */
public final class VideoFrameProcessor {
    public interface ProgressListener {
        void onProgress(int completedFrames, int totalFrames);
    }

    private final FaceSwapEngine engine;
    private final AtomicBoolean cancelled = new AtomicBoolean(false);

    public VideoFrameProcessor(FaceSwapEngine engine) {
        if (engine == null) throw new IllegalArgumentException("engine is required");
        this.engine = engine;
    }

    public void cancel() {
        cancelled.set(true);
    }

    public boolean isCancelled() {
        return cancelled.get();
    }

    /**
     * Processes frames in presentation order. The caller retains ownership of
     * input frames; ownership of every returned bitmap belongs to the caller.
     * If processing fails, already-created output bitmaps are recycled.
     */
    public List<Bitmap> process(Bitmap sourceFace,
                                List<Bitmap> decodedFrames,
                                ProgressListener listener) throws Exception {
        if (sourceFace == null) throw new IllegalArgumentException("sourceFace is required");
        if (decodedFrames == null || decodedFrames.isEmpty()) {
            throw new IllegalArgumentException("No decoded video frames supplied");
        }
        if (!engine.isInitialized()) {
            throw new IllegalStateException("Initialize the face-swap engine before processing video");
        }

        cancelled.set(false);
        List<Bitmap> output = new ArrayList<>(decodedFrames.size());
        try {
            for (int i = 0; i < decodedFrames.size(); i++) {
                if (cancelled.get() || Thread.currentThread().isInterrupted()) {
                    throw new InterruptedException("Video processing cancelled");
                }
                Bitmap frame = decodedFrames.get(i);
                if (frame == null) throw new IllegalArgumentException("Decoded frame " + i + " is null");

                output.add(engine.swap(sourceFace, frame));
                if (listener != null) listener.onProgress(i + 1, decodedFrames.size());
            }
            return output;
        } catch (Exception error) {
            for (Bitmap bitmap : output) {
                if (bitmap != null && !bitmap.isRecycled()) bitmap.recycle();
            }
            throw error;
        }
    }
}
