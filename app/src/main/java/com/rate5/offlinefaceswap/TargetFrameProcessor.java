package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtEnvironment;

import java.io.IOException;
import java.util.List;

/**
 * Experimental one-frame processing chain:
 * YuNet target detection -> GHOST alignment/inference -> inverse warp compositing.
 * The source identity embedding must already be prepared from a permitted photo.
 */
public final class TargetFrameProcessor {
    private final YuNetFaceDetector detector;
    private final GhostFaceSwapper swapper;

    public TargetFrameProcessor(OrtEnvironment environment, OrtSession detectorSession,
                                OrtSession ghostSession) {
        detector = new YuNetFaceDetector(environment, detectorSession);
        swapper = new GhostFaceSwapper(environment, ghostSession);
    }

    /** Processes the highest-confidence face in one frame; caller owns result. */
    public Bitmap processFrame(Bitmap frame, float[] convertedSourceEmbedding)
            throws OrtException, IOException {
        if (frame == null || frame.isRecycled()) {
            throw new IOException("The target video frame is unavailable.");
        }
        List<YuNetFaceDetector.Face> faces = detector.detect(frame);
        if (faces.isEmpty()) {
            throw new IOException("No target face was detected in this frame.");
        }
        YuNetFaceDetector.Face target = faces.get(0);
        Bitmap aligned = FaceAligner.align(frame, target.landmarks, FaceAligner.GHOST_SIZE);
        Bitmap generated = null;
        try {
            generated = swapper.swapAlignedFace(aligned, convertedSourceEmbedding);
            return FaceCompositor.composite(frame, generated, target.landmarks);
        } finally {
            if (!aligned.isRecycled()) aligned.recycle();
            if (generated != null && !generated.isRecycled()) generated.recycle();
        }
    }
}
