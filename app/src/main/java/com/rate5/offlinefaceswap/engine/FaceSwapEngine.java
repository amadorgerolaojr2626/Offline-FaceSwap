package com.rate5.offlinefaceswap.engine;

import android.content.Context;
import android.graphics.Bitmap;

/**
 * Owns the local ONNX face-swap pipeline.
 * Call initialize() and swap() from a background executor, never the UI thread.
 */
public final class FaceSwapEngine implements AutoCloseable {
    private final FaceDetector detector;
    private final FaceEmbedder embedder;
    private final FaceSwapper swapper;
    private FaceFusionProcessor processor;
    private boolean initialized;

    public FaceSwapEngine(Context context) {
        Context app = context.getApplicationContext();
        detector = new FaceDetector(app);
        embedder = new FaceEmbedder(app);
        swapper = new FaceSwapper(app);
    }

    public synchronized void initialize() throws Exception {
        if (initialized) return;
        try {
            detector.initialize();
            embedder.initialize();
            swapper.initialize();
            processor = new FaceFusionProcessor(detector, embedder, swapper);
            initialized = true;
        } catch (Exception error) {
            close();
            throw error;
        }
    }

    /** Returns a new bitmap; caller owns and must recycle it when finished. */
    public Bitmap swap(Bitmap sourceFace, Bitmap targetImage) throws Exception {
        if (!initialized || processor == null) {
            throw new IllegalStateException("Face-swap models are not initialized");
        }
        return processor.processFaceFusion(sourceFace, targetImage);
    }

    /** Compute the source identity vector once before processing a video. */
    public float[] prepareSourceEmbedding(Bitmap sourceFace) throws Exception {
        if (!initialized || processor == null) {
            throw new IllegalStateException("Face-swap models are not initialized");
        }
        return processor.prepareSourceEmbedding(sourceFace);
    }

    /** Process a frame using a precomputed source identity vector. */
    public Bitmap swapWithEmbedding(Bitmap targetFrame, float[] sourceEmbedding) throws Exception {
        if (!initialized || processor == null) {
            throw new IllegalStateException("Face-swap models are not initialized");
        }
        return processor.processFaceFusionWithEmbedding(targetFrame, sourceEmbedding);
    }

    public synchronized boolean isInitialized() {
        return initialized;
    }

    /** Release all ONNX sessions when the app no longer needs the engine. */
    @Override
    public synchronized void close() {
        initialized = false;
        processor = null;
        detector.close();
        embedder.close();
        swapper.close();
    }
}
