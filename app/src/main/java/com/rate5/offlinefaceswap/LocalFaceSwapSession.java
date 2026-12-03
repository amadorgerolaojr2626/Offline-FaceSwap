package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import java.io.File;

/**
 * Reusable on-device swap session for video processing.
 * Loads the two ONNX sessions once and computes the source identity once,
 * then reuses them for every target frame. The caller owns all input/output
 * bitmaps; close this session when the video job finishes.
 */
public final class LocalFaceSwapSession implements AutoCloseable {
    private final ArcFaceIdentityModel identityModel;
    private final OnnxFaceSwapModel swapModel;
    private final float[] mappedSourceIdentity;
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
            } finally {
                aligned.recycle();
            }
            swapModel = createdSwap;
        } catch (Exception error) {
            if (createdSwap != null) {
                try { createdSwap.close(); } catch (Exception ignored) { }
            }
            try { identityModel.close(); } catch (Exception ignored) { }
            throw error;
        }
    }

    /** Process one decoded video frame and return a new composited bitmap. */
    public synchronized Bitmap processFrame(Bitmap targetFrame, float[] targetLandmarks) throws Exception {
        if (closed) throw new IllegalStateException("The face-swap session is already closed.");
        if (targetFrame == null || targetFrame.isRecycled()
                || targetLandmarks == null || targetLandmarks.length != 10) {
            throw new IllegalArgumentException("A valid video frame and five target landmarks are required.");
        }
        Bitmap alignedTarget = null;
        Bitmap swappedFace = null;
        try {
            alignedTarget = FaceTensorPreprocessor.alignSwap128(targetFrame, targetLandmarks);
            float[] targetTensor = FaceTensorPreprocessor.toRgbNchw(alignedTarget);
            float[] generated = swapModel.swapAlignedFace(targetTensor, mappedSourceIdentity);
            swappedFace = bitmapFromNchw(generated);
            return FaceFrameCompositor.composite(targetFrame, swappedFace, targetLandmarks);
        } finally {
            if (alignedTarget != null && !alignedTarget.isRecycled()) alignedTarget.recycle();
            if (swappedFace != null && !swappedFace.isRecycled()) swappedFace.recycle();
        }
    }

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
