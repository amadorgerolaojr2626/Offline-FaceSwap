package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.util.List;

/** One-frame chain: YuNet fallback -> 478-point 3D mesh anchors -> GHOST -> 68-point mask. */
public final class TargetFrameProcessor {
    private final YuNetFaceDetector detector;
    private final GhostFaceSwapper swapper;
    private final FaceLandmarker68 landmarker68;
    private final FaceMesh3D faceMesh3D;

    public TargetFrameProcessor(OrtEnvironment environment, OrtSession detectorSession,
                                OrtSession ghostSession, OrtSession landmark68Session,
                                FaceMesh3D faceMesh3D) throws IOException, OrtException {
        detector = new YuNetFaceDetector(environment, detectorSession);
        swapper = new GhostFaceSwapper(environment, ghostSession);
        landmarker68 = new FaceLandmarker68(environment, landmark68Session);
        this.faceMesh3D = faceMesh3D;
    }

    public Bitmap processFrame(Bitmap frame, float[] convertedSourceEmbedding)
            throws OrtException, IOException {
        if (frame == null || frame.isRecycled()) throw new IOException("The target image/frame is unavailable.");
        List<YuNetFaceDetector.Face> faces = detector.detect(frame);
        if (faces.isEmpty()) return frame.copy(Bitmap.Config.ARGB_8888, false);

        YuNetFaceDetector.Face target = faces.get(0);
        FaceMesh3D.MeshResult mesh = null;
        try {
            mesh = faceMesh3D.detect(frame);
        } catch (RuntimeException ignored) {
            // Keep the tested YuNet five-point fallback if 3D inference cannot run on this image.
        }
        // The 3D mesh's projected eye/nose/mouth anchors replace detector anchors for GHOST
        // alignment. The five-point model contract itself is intentionally unchanged.
        float[][] alignment5 = mesh != null ? mesh.anchors5 : target.landmarks;
        Bitmap aligned = FaceAligner.align(frame, alignment5, FaceAligner.GHOST_SIZE);
        Bitmap generated = null;
        try {
            generated = swapper.swapAlignedFace(aligned, convertedSourceEmbedding);
            // Match generated skin color/exposure to the target lighting before compositing.
            FaceColorMatcher.matchToTarget(aligned, generated);
            float[][] landmarks68 = landmarker68.detect(frame, target);
            return FaceCompositor.composite(frame, generated, alignment5, landmarks68,
                    mesh != null ? mesh.faceOval : null);
        } finally {
            if (!aligned.isRecycled()) aligned.recycle();
            if (generated != null && !generated.isRecycled()) generated.recycle();
        }
    }
}
