package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.util.List;

/**
 * One-frame chain: YuNet detection -> GHOST alignment/inference ->
 * 2DFAN4 contour landmarks -> inverse-warp compositing.
 */
public final class TargetFrameProcessor {
    private final YuNetFaceDetector detector;
    private final GhostFaceSwapper swapper;
    private final FaceLandmarker68 landmarker68;

    public TargetFrameProcessor(OrtEnvironment environment, OrtSession detectorSession,
                                OrtSession ghostSession, OrtSession landmark68Session)
            throws IOException, OrtException {
        detector = new YuNetFaceDetector(environment, detectorSession);
        swapper = new GhostFaceSwapper(environment, ghostSession);
        landmarker68 = new FaceLandmarker68(environment, landmark68Session);
    }

    /** Processes the highest-confidence face in one frame; caller owns result. */
    public Bitmap processFrame(Bitmap frame, float[] convertedSourceEmbedding)
            throws OrtException, IOException {
        if (frame == null || frame.isRecycled()) {
            throw new IOException("The target video frame is unavailable.");
        }
        List<YuNetFaceDetector.Face> faces = detector.detect(frame);
        if (faces.isEmpty()) {
            return frame.copy(Bitmap.Config.ARGB_8888, false);
        }
        YuNetFaceDetector.Face target = faces.get(0);
        Bitmap aligned = FaceAligner.align(frame, target.landmarks, FaceAligner.GHOST_SIZE);
        Bitmap generated = null;
        try {
            generated = swapper.swapAlignedFace(aligned, convertedSourceEmbedding);
            float[][] landmarks68 = landmarker68.detect(frame, target);
            // Never paint a generated face over an uncertain/occluded mouth.
            // Keep the original frame intact until reliable mouth geometry is available.
            if (landmarks68 == null) {
                return frame.copy(Bitmap.Config.ARGB_8888, false);
            }
            return FaceCompositor.composite(frame, generated, target.landmarks, landmarks68);
        } finally {
            if (!aligned.isRecycled()) aligned.recycle();
            if (generated != null && !generated.isRecycled()) generated.recycle();
        }
    }
}
