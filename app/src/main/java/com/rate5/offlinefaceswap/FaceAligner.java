package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;

import java.io.IOException;

/**
 * Five-point similarity alignment for AuraFace (112) and GHOST (256).
 * Landmark order: left eye, right eye, nose, left mouth, right mouth.
 */
public final class FaceAligner {
    public static final int OUTPUT_SIZE = 112;
    public static final int GHOST_SIZE = 256;

    private static final float[][] TEMPLATE = {
            {38.2946f, 51.6963f},
            {73.5318f, 51.5014f},
            {56.0252f, 71.7366f},
            {41.5493f, 92.3655f},
            {70.7299f, 92.2041f}
    };

    private FaceAligner() { }

    public static Bitmap align(Bitmap source, float[][] landmarks) throws IOException {
        return align(source, landmarks, OUTPUT_SIZE);
    }

    /** Returns a caller-owned aligned bitmap at the requested square size. */
    public static Bitmap align(Bitmap source, float[][] landmarks, int outputSize)
            throws IOException {
        if (source == null || source.isRecycled()) {
            throw new IOException("The source frame is unavailable.");
        }
        if (outputSize != OUTPUT_SIZE && outputSize != GHOST_SIZE) {
            throw new IOException("Unsupported face-alignment output size.");
        }
        if (landmarks == null || landmarks.length != 5) {
            throw new IOException("Exactly five facial landmarks are required.");
        }
        for (float[] point : landmarks) {
            if (point == null || point.length < 2
                    || !Float.isFinite(point[0]) || !Float.isFinite(point[1])) {
                throw new IOException("Facial landmark coordinates are invalid.");
            }
        }

        Matrix transform = estimateSimilarityTransform(landmarks, outputSize / 112.0f);
        Bitmap aligned = Bitmap.createBitmap(outputSize, outputSize, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(aligned);
        canvas.drawColor(Color.BLACK);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        canvas.drawBitmap(source, transform, paint);
        return aligned;
    }

    private static Matrix estimateSimilarityTransform(float[][] sourcePoints, float scale)
            throws IOException {
        double sourceMeanX = 0, sourceMeanY = 0;
        double targetMeanX = 0, targetMeanY = 0;
        for (int i = 0; i < 5; i++) {
            sourceMeanX += sourcePoints[i][0];
            sourceMeanY += sourcePoints[i][1];
            targetMeanX += TEMPLATE[i][0] * scale;
            targetMeanY += TEMPLATE[i][1] * scale;
        }
        sourceMeanX /= 5.0;
        sourceMeanY /= 5.0;
        targetMeanX /= 5.0;
        targetMeanY /= 5.0;

        double dot = 0;
        double cross = 0;
        double norm = 0;
        for (int i = 0; i < 5; i++) {
            double x = sourcePoints[i][0] - sourceMeanX;
            double y = sourcePoints[i][1] - sourceMeanY;
            double u = TEMPLATE[i][0] * scale - targetMeanX;
            double v = TEMPLATE[i][1] * scale - targetMeanY;
            dot += x * u + y * v;
            cross += x * v - y * u;
            norm += x * x + y * y;
        }
        if (norm < 1.0e-6) {
            throw new IOException("Facial landmarks are too close together to align.");
        }

        double a = dot / norm;
        double b = cross / norm;
        float scaleA = (float) a;
        float scaleB = (float) b;
        float translateX = (float) (targetMeanX - a * sourceMeanX + b * sourceMeanY);
        float translateY = (float) (targetMeanY - b * sourceMeanX - a * sourceMeanY);

        Matrix matrix = new Matrix();
        matrix.setValues(new float[] {
                scaleA, -scaleB, translateX,
                scaleB,  scaleA, translateY,
                0f,      0f,     1f
        });
        return matrix;
    }
}
