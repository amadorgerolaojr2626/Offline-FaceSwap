package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.BlurMaskFilter;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PorterDuff;
import android.graphics.PorterDuffXfermode;

import java.util.Objects;

/** Places the generated face back into the frame using the detected face outline. */
public final class FaceFrameCompositor {
    private static final int SIZE = OnnxFaceSwapModel.FACE_SIZE;

    private FaceFrameCompositor() { }

    public static Bitmap composite(Bitmap originalFrame, Bitmap swappedAlignedFace,
                                   float[] targetLandmarks) {
        return composite(originalFrame, swappedAlignedFace, targetLandmarks, null);
    }

    /**
     * faceContour contains the ML Kit face-oval points in original-frame coordinates.
     * The contour is transformed into aligned-crop coordinates and used as the blend
     * boundary; an ellipse is retained only as a fallback when no contour is available.
     */
    public static Bitmap composite(Bitmap originalFrame, Bitmap swappedAlignedFace,
                                   float[] targetLandmarks, float[] faceContour) {
        Objects.requireNonNull(originalFrame, "originalFrame");
        Objects.requireNonNull(swappedAlignedFace, "swappedAlignedFace");
        if (originalFrame.isRecycled() || swappedAlignedFace.isRecycled()
                || swappedAlignedFace.getWidth() != SIZE || swappedAlignedFace.getHeight() != SIZE
                || targetLandmarks == null || targetLandmarks.length != 10) {
            throw new IllegalArgumentException("A frame, 128x128 swapped face, and five landmarks are required.");
        }

        // createAlignmentMatrix maps original-frame coordinates into the aligned 128px crop.
        Matrix frameToAligned = createAlignmentMatrix(targetLandmarks);
        Matrix alignedToFrame = new Matrix();
        if (!frameToAligned.invert(alignedToFrame)) {
            throw new IllegalArgumentException("Could not invert the face alignment transform.");
        }

        // Roll back to the original soft-ellipse blend. The contour-mask path is disabled
        // because it can create clipped or patchy face overlays when contour points drift.
        // Keep the four-argument method for compatibility with the current video processor.
        Bitmap masked = makeSoftEllipseMask(swappedAlignedFace);
        Bitmap output = originalFrame.copy(Bitmap.Config.ARGB_8888, true);
        try {
            Canvas canvas = new Canvas(output);
            Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
            // The generated bitmap is in aligned-crop coordinates; map it back to the video frame.
            canvas.drawBitmap(masked, alignedToFrame, paint);
            return output;
        } catch (RuntimeException error) {
            output.recycle();
            throw error;
        } finally {
            masked.recycle();
        }
    }

    private static Matrix createAlignmentMatrix(float[] landmarks) {
        // Must mirror the exact ReSwapper 128px input alignment template.
        float[] reference = FaceTensorPreprocessor.getSwap128ReferenceLandmarks();
        double sxMean = 0, syMean = 0, txMean = 0, tyMean = 0;
        for (int i = 0; i < 5; i++) {
            sxMean += landmarks[i * 2];
            syMean += landmarks[i * 2 + 1];
            txMean += reference[i * 2];
            tyMean += reference[i * 2 + 1];
        }
        sxMean /= 5.0; syMean /= 5.0; txMean /= 5.0; tyMean /= 5.0;
        double denominator = 0, dot = 0, cross = 0;
        for (int i = 0; i < 5; i++) {
            double sx = landmarks[i * 2] - sxMean;
            double sy = landmarks[i * 2 + 1] - syMean;
            double tx = reference[i * 2] - txMean;
            double ty = reference[i * 2 + 1] - tyMean;
            denominator += sx * sx + sy * sy;
            dot += sx * tx + sy * ty;
            cross += sx * ty - sy * tx;
        }
        if (denominator < 1e-6) throw new IllegalArgumentException("Face landmarks are too close together.");
        float a = (float) (dot / denominator);
        float b = (float) (cross / denominator);
        float translateX = (float) (txMean - a * sxMean + b * syMean);
        float translateY = (float) (tyMean - b * sxMean - a * syMean);
        Matrix matrix = new Matrix();
        matrix.setValues(new float[] {a, -b, translateX, b, a, translateY, 0, 0, 1});
        return matrix;
    }

    private static Bitmap makeContourMask(Bitmap face, float[] contour, Matrix frameToAligned) {
        float[] points = contour.clone();
        for (float point : points) {
            if (!Float.isFinite(point)) return makeSoftEllipseMask(face);
        }
        frameToAligned.mapPoints(points);
        Path path = new Path();
        path.moveTo(points[0], points[1]);
        for (int i = 2; i < points.length; i += 2) path.lineTo(points[i], points[i + 1]);
        path.close();

        Bitmap mask = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888);
        Canvas maskCanvas = new Canvas(mask);
        Paint maskPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        maskPaint.setColor(Color.WHITE);
        maskPaint.setStyle(Paint.Style.FILL);
        maskPaint.setMaskFilter(new BlurMaskFilter(3.5f, BlurMaskFilter.Blur.NORMAL));
        maskCanvas.drawPath(path, maskPaint);

        Bitmap result = face.copy(Bitmap.Config.ARGB_8888, true);
        Canvas resultCanvas = new Canvas(result);
        Paint apply = new Paint(Paint.ANTI_ALIAS_FLAG);
        apply.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.DST_IN));
        resultCanvas.drawBitmap(mask, 0, 0, apply);
        apply.setXfermode(null);
        mask.recycle();
        return result;
    }

    private static Bitmap makeSoftEllipseMask(Bitmap face) {
        Bitmap result = face.copy(Bitmap.Config.ARGB_8888, true);
        int[] pixels = new int[SIZE * SIZE];
        result.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                float dx = (x - 63.5f) / 62.0f;
                float dy = (y - 67.0f) / 64.0f;
                float radius = (float) Math.sqrt(dx * dx + dy * dy);
                float t = clamp((1.0f - radius) / 0.18f);
                float alpha = t * t * (3.0f - 2.0f * t);
                int index = y * SIZE + x;
                pixels[index] = (Math.round(alpha * 255.0f) << 24) | (pixels[index] & 0x00FFFFFF);
            }
        }
        result.setPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        return result;
    }

    private static float clamp(float value) {
        return Math.max(0.0f, Math.min(1.0f, value));
    }
}
