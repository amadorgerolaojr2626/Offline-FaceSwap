package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Rect;

import java.util.Objects;

/**
 * Converts a detected face region into the generator's RGB NCHW input.
 * This is crop/resize preprocessing only; it does not create identity embeddings.
 */
public final class FaceTensorPreprocessor {
    private FaceTensorPreprocessor() { }

    public static Bitmap cropFace(Bitmap image, Rect faceBounds, float paddingScale) {
        Objects.requireNonNull(image, "image");
        Objects.requireNonNull(faceBounds, "faceBounds");
        if (image.isRecycled() || faceBounds.isEmpty()
                || !Float.isFinite(paddingScale) || paddingScale < 1.0f) {
            throw new IllegalArgumentException("Invalid image, face bounds, or padding.");
        }

        float centerX = faceBounds.exactCenterX();
        float centerY = faceBounds.exactCenterY();
        int side = Math.max(1, Math.round(Math.max(faceBounds.width(), faceBounds.height()) * paddingScale));
        int left = Math.round(centerX - side / 2f);
        int top = Math.round(centerY - side / 2f);
        int right = left + side;
        int bottom = top + side;

        // Clamp to the available image. The resulting crop remains square when possible.
        left = Math.max(0, left);
        top = Math.max(0, top);
        right = Math.min(image.getWidth(), right);
        bottom = Math.min(image.getHeight(), bottom);
        int width = right - left;
        int height = bottom - top;
        if (width <= 0 || height <= 0) {
            throw new IllegalArgumentException("Detected face is outside the image.");
        }
        int cropSide = Math.min(width, height);
        int cropLeft = Math.max(0, Math.min(image.getWidth() - cropSide,
                Math.round(centerX - cropSide / 2f)));
        int cropTop = Math.max(0, Math.min(image.getHeight() - cropSide,
                Math.round(centerY - cropSide / 2f)));
        Bitmap square = Bitmap.createBitmap(image, cropLeft, cropTop, cropSide, cropSide);
        Bitmap resized = Bitmap.createScaledBitmap(square, OnnxFaceSwapModel.FACE_SIZE,
                OnnxFaceSwapModel.FACE_SIZE, true);
        if (square != resized) square.recycle();
        return resized;
    }

    /** Returns channel-first RGB float data [1,3,128,128], scaled to [0,1]. */
    public static float[] toRgbNchw(Bitmap face128) {
        Objects.requireNonNull(face128, "face128");
        if (face128.isRecycled() || face128.getWidth() != OnnxFaceSwapModel.FACE_SIZE
                || face128.getHeight() != OnnxFaceSwapModel.FACE_SIZE) {
            throw new IllegalArgumentException("Expected a live 128 x 128 face bitmap.");
        }

        int size = OnnxFaceSwapModel.FACE_SIZE;
        int[] pixels = new int[size * size];
        face128.getPixels(pixels, 0, size, 0, 0, size, size);
        float[] tensor = new float[3 * size * size];
        int plane = size * size;
        for (int i = 0; i < pixels.length; i++) {
            int color = pixels[i];
            tensor[i] = ((color >> 16) & 0xFF) / 255.0f;
            tensor[plane + i] = ((color >> 8) & 0xFF) / 255.0f;
            tensor[2 * plane + i] = (color & 0xFF) / 255.0f;
        }
        return tensor;
    }
}
