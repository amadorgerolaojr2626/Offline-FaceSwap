package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import java.io.File;

/** Reusable local swap session. Model weights and user media remain on-device. */
public final class LocalFaceSwapSession implements AutoCloseable {
    private final ArcFaceIdentityModel identityModel;
    private final OnnxFaceSwapModel swapModel;
    private final float[] mappedSourceIdentity;
    private final String identityDiagnostic;
    private String lastFaceDiagnostic = "No generated face has been checked yet.";
    private boolean closed;

    public LocalFaceSwapSession(Bitmap sourceImage, float[] sourceLandmarks,
                                File arcFaceFile, File swapFile, File emapFile) throws Exception {
        if (sourceImage == null || sourceImage.isRecycled()
                || sourceLandmarks == null || sourceLandmarks.length != 10) {
            throw new IllegalArgumentException("A source photo and five facial landmarks are required.");
        }
        identityModel = new ArcFaceIdentityModel(arcFaceFile);
        OnnxFaceSwapModel createdSwap = null;
        try {
            createdSwap = new OnnxFaceSwapModel(swapFile);
            Bitmap aligned = FaceTensorPreprocessor.alignArcFace112(sourceImage, sourceLandmarks);
            try {
                float[] input = FaceTensorPreprocessor.toArcFaceNhwc(aligned);
                float[] embedding = identityModel.embed(input);
                mappedSourceIdentity = ArcFaceIdentityModel.applyGeneratorMapping(embedding, emapFile);
                identityDiagnostic = FaceSwapDiagnostics.tensorSummary("Source identity", mappedSourceIdentity);
            } finally {
                aligned.recycle();
            }
            swapModel = createdSwap;
        } catch (Exception error) {
            if (createdSwap != null) try { createdSwap.close(); } catch (Exception ignored) { }
            try { identityModel.close(); } catch (Exception ignored) { }
            throw error;
        }
    }

    public synchronized Bitmap processFrame(Bitmap targetFrame, float[] targetLandmarks) throws Exception {
        return processFrame(targetFrame, targetLandmarks, null);
    }

    public synchronized Bitmap processFrame(Bitmap targetFrame, float[] targetLandmarks,
                                            float[] targetFaceContour) throws Exception {
        if (closed) throw new IllegalStateException("The face-swap session is already closed.");
        if (targetFrame == null || targetFrame.isRecycled()
                || targetLandmarks == null || targetLandmarks.length != 10) {
            throw new IllegalArgumentException("A valid frame and five target landmarks are required.");
        }
        Bitmap alignedTarget = null;
        Bitmap swappedFace = null;
        try {
            alignedTarget = FaceTensorPreprocessor.alignSwap128(targetFrame, targetLandmarks);
            float[] targetTensor = FaceTensorPreprocessor.toRgbNchw(alignedTarget);
            float[] generated = swapModel.swapAlignedFace(targetTensor, mappedSourceIdentity);
            lastFaceDiagnostic = identityDiagnostic + "\n"
                    + FaceSwapDiagnostics.tensorSummary("Aligned target", targetTensor) + "\n"
                    + FaceSwapDiagnostics.tensorSummary("AI generated face", generated);
            swappedFace = bitmapFromNchw(generated);
            lastFaceDiagnostic += "\n" + FaceSwapDiagnostics.bitmapSummary("Generated face before blending", swappedFace);
            // Use the original build's soft elliptical blend instead of the newer
            // contour mask while retaining the corrected 128px alignment transform.
            return FaceFrameCompositor.composite(targetFrame, swappedFace, targetLandmarks);
        } finally {
            if (alignedTarget != null && !alignedTarget.isRecycled()) alignedTarget.recycle();
            if (swappedFace != null && !swappedFace.isRecycled()) swappedFace.recycle();
        }
    }

    public synchronized String getLastFaceDiagnostic() { return lastFaceDiagnostic; }

    private static Bitmap bitmapFromNchw(float[] tensor) {
        final int side = OnnxFaceSwapModel.FACE_SIZE;
        final int plane = side * side;
        if (tensor == null || tensor.length != plane * 3) {
            throw new IllegalArgumentException("The swap generator returned an invalid image tensor.");
        }
        Bitmap bitmap = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888);
        int[] pixels = new int[plane];
        for (int i = 0; i < plane; i++) {
            float r = tensor[i], g = tensor[plane + i], b = tensor[2 * plane + i];
            if (!Float.isFinite(r) || !Float.isFinite(g) || !Float.isFinite(b)) {
                bitmap.recycle();
                throw new IllegalStateException("The generator returned non-finite pixel values.");
            }
            pixels[i] = android.graphics.Color.rgb(toByte(r), toByte(g), toByte(b));
        }
        bitmap.setPixels(pixels, 0, side, 0, 0, side, side);
        return bitmap;
    }

    private static int toByte(float value) {
        return Math.max(0, Math.min(255, Math.round(value * 255.0f)));
    }

    @Override
    public synchronized void close() throws Exception {
        if (closed) return;
        closed = true;
        Exception failure = null;
        try { swapModel.close(); } catch (Exception error) { failure = error; }
        try { identityModel.close(); } catch (Exception error) {
            if (failure == null) failure = error;
        }
        if (failure != null) throw failure;
    }
}
