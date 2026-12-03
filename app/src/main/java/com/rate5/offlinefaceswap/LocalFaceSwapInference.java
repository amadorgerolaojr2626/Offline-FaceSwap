package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Color;

import java.io.File;

/**
 * Connects the local ArcFace encoder, matching EMAP matrix and face generator.
 * This stage swaps one aligned face crop. Video decoding, face tracking,
 * full-frame compositing and MP4 export are separate pipeline stages.
 */
public final class LocalFaceSwapInference {
    private LocalFaceSwapInference() { }

    public static Bitmap swapAlignedFace(
            Bitmap sourceImage,
            float[] sourceLandmarks,
            Bitmap targetImage,
            float[] targetLandmarks,
            File arcFaceModel,
            File swapModel,
            File emapMatrix) throws Exception {

        if (sourceImage == null || targetImage == null
                || sourceImage.isRecycled() || targetImage.isRecycled()) {
            throw new IllegalArgumentException("Both selected images must be available.");
        }

        Bitmap source112 = null;
        Bitmap target128 = null;
        try (ArcFaceIdentityModel identity = new ArcFaceIdentityModel(arcFaceModel);
             OnnxFaceSwapModel generator = new OnnxFaceSwapModel(swapModel)) {

            source112 = FaceTensorPreprocessor.alignArcFace112(sourceImage, sourceLandmarks);
            float[] arcFaceInput = FaceTensorPreprocessor.toArcFaceNhwc(source112);
            float[] embedding = identity.embed(arcFaceInput);
            float[] mappedIdentity = ArcFaceIdentityModel.applyGeneratorMapping(embedding, emapMatrix);

            target128 = FaceTensorPreprocessor.alignSwap128(targetImage, targetLandmarks);
            float[] targetTensor = FaceTensorPreprocessor.toRgbNchw(target128);
            float[] swappedTensor = generator.swapAlignedFace(targetTensor, mappedIdentity);
            return toBitmap(swappedTensor);
        } finally {
            if (source112 != null && !source112.isRecycled()) source112.recycle();
            if (target128 != null && !target128.isRecycled()) target128.recycle();
        }
    }

    /**
     * Swaps one detected face and composites it back into a copy of the full frame.
     * The caller retains ownership of all input bitmaps.
     */
    public static Bitmap swapAndCompositeFrame(
            Bitmap sourceImage,
            float[] sourceLandmarks,
            Bitmap targetFrame,
            float[] targetLandmarks,
            File arcFaceModel,
            File swapModel,
            File emapMatrix) throws Exception {
        Bitmap swappedAligned = null;
        try {
            swappedAligned = swapAlignedFace(sourceImage, sourceLandmarks, targetFrame,
                    targetLandmarks, arcFaceModel, swapModel, emapMatrix);
            return FaceFrameCompositor.composite(targetFrame, swappedAligned, targetLandmarks);
        } finally {
            if (swappedAligned != null && !swappedAligned.isRecycled()) {
                swappedAligned.recycle();
            }
        }
    }

    private static Bitmap toBitmap(float[] nchw) {
        int side = OnnxFaceSwapModel.FACE_SIZE;
        int plane = side * side;
        if (nchw == null || nchw.length != plane * 3) {
            throw new IllegalArgumentException("The generator returned an invalid image tensor.");
        }
        Bitmap result = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888);
        int[] pixels = new int[plane];
        for (int i = 0; i < plane; i++) {
            int red = toByte(nchw[i]);
            int green = toByte(nchw[plane + i]);
            int blue = toByte(nchw[2 * plane + i]);
            pixels[i] = Color.rgb(red, green, blue);
        }
        result.setPixels(pixels, 0, side, 0, 0, side, side);
        return result;
    }

    private static int toByte(float value) {
        if (!Float.isFinite(value)) {
            throw new IllegalStateException("The generator produced a non-finite pixel value.");
        }
        // ReSwapper generator output is expected in RGB [0,1].
        return Math.max(0, Math.min(255, Math.round(value * 255.0f)));
    }
}
