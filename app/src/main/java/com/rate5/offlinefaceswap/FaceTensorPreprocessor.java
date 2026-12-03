package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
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
    /**
     * Aligns a face to the standard five-point ArcFace 112x112 template.
     * Landmark order: viewer-left eye, viewer-right eye, nose, viewer-left mouth, viewer-right mouth.
     */
    public static Bitmap alignArcFace112(Bitmap image, float[] landmarks) {
        return alignToTemplate(image, landmarks, 112);
    }

    /** Aligns a detected target face to the swap generator's 128 x 128 input geometry. */
    public static Bitmap alignSwap128(Bitmap image, float[] landmarks) {
        return alignToTemplate(image, landmarks, OnnxFaceSwapModel.FACE_SIZE);
    }

    /** Exact 128x128 landmark template used by ReSwapper's face_align.estimate_norm. */
    public static float[] getSwap128ReferenceLandmarks() {
        return new float[] {
                46.2946f, 51.6963f,
                81.5318f, 51.5014f,
                64.0252f, 71.7366f,
                49.5493f, 92.3655f,
                78.7299f, 92.2041f
        };
    }

    private static Bitmap alignToTemplate(Bitmap image, float[] landmarks, int outputSize) {
        Objects.requireNonNull(image, "image");
        if (image.isRecycled() || landmarks == null || landmarks.length != 10) {
            throw new IllegalArgumentException("Five valid facial landmarks are required.");
        }
        for (float point : landmarks) {
            if (!Float.isFinite(point)) {
                throw new IllegalArgumentException("Face landmarks contain an invalid coordinate.");
            }
        }

        // ReSwapper's 128px training alignment is NOT a 112px template
        // scaled to 128. Its estimate_norm(128) keeps the ArcFace y values
        // and shifts every x coordinate by +8 pixels.
        float[] reference = outputSize == OnnxFaceSwapModel.FACE_SIZE
                ? getSwap128ReferenceLandmarks()
                : new float[] {
                        38.2946f, 51.6963f,
                        73.5318f, 51.5014f,
                        56.0252f, 71.7366f,
                        41.5493f, 92.3655f,
                        70.7299f, 92.2041f
                };
        double sourceMeanX = 0, sourceMeanY = 0, targetMeanX = 0, targetMeanY = 0;
        for (int i = 0; i < 5; i++) {
            sourceMeanX += landmarks[i * 2];
            sourceMeanY += landmarks[i * 2 + 1];
            targetMeanX += reference[i * 2];
            targetMeanY += reference[i * 2 + 1];
        }
        sourceMeanX /= 5.0;
        sourceMeanY /= 5.0;
        targetMeanX /= 5.0;
        targetMeanY /= 5.0;

        double denominator = 0, dot = 0, cross = 0;
        for (int i = 0; i < 5; i++) {
            double sx = landmarks[i * 2] - sourceMeanX;
            double sy = landmarks[i * 2 + 1] - sourceMeanY;
            double tx = reference[i * 2] - targetMeanX;
            double ty = reference[i * 2 + 1] - targetMeanY;
            denominator += sx * sx + sy * sy;
            dot += sx * tx + sy * ty;
            cross += sx * ty - sy * tx;
        }
        if (denominator < 1e-6) {
            throw new IllegalArgumentException("Face landmarks are too close together to align.");
        }
        float a = (float) (dot / denominator);
        float b = (float) (cross / denominator);
        float translateX = (float) (targetMeanX - a * sourceMeanX + b * sourceMeanY);
        float translateY = (float) (targetMeanY - b * sourceMeanX - a * sourceMeanY);

        Matrix transform = new Matrix();
        transform.setValues(new float[] {a, -b, translateX, b, a, translateY, 0, 0, 1});
        Bitmap aligned = Bitmap.createBitmap(outputSize, outputSize, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(aligned);
        canvas.drawColor(Color.BLACK);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        canvas.drawBitmap(image, transform, paint);
        return aligned;
    }

    /** Converts an aligned ArcFace crop to RGB NHWC float input in [-1, 1]. */
    public static float[] toArcFaceNhwc(Bitmap aligned112) {
        Objects.requireNonNull(aligned112, "aligned112");
        if (aligned112.isRecycled() || aligned112.getWidth() != 112 || aligned112.getHeight() != 112) {
            throw new IllegalArgumentException("Expected an aligned 112 x 112 face bitmap.");
        }
        int[] pixels = new int[112 * 112];
        aligned112.getPixels(pixels, 0, 112, 0, 0, 112, 112);
        float[] input = new float[pixels.length * 3];
        for (int i = 0; i < pixels.length; i++) {
            int color = pixels[i];
            input[i * 3] = (((color >> 16) & 0xFF) - 127.5f) / 127.5f;
            input[i * 3 + 1] = (((color >> 8) & 0xFF) - 127.5f) / 127.5f;
            input[i * 3 + 2] = ((color & 0xFF) - 127.5f) / 127.5f;
        }
        return input;
    }

}
