package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.PorterDuff;
import android.graphics.PorterDuffXfermode;
import android.graphics.RadialGradient;
import android.graphics.Shader;

import java.io.IOException;

/**
 * Maps a generated 256x256 GHOST crop back into the original video frame.
 * Uses the same five-point similarity transform as FaceAligner and a soft
 * radial alpha mask to reduce hard square edges. Visual quality needs testing.
 */
public final class FaceCompositor {
    private static final int SIZE = 256;
    private static final float[][] TEMPLATE = {
            {38.2946f, 51.6963f},
            {73.5318f, 51.5014f},
            {56.0252f, 71.7366f},
            {41.5493f, 92.3655f},
            {70.7299f, 92.2041f}
    };
    private FaceCompositor() { }

    /** Returns a new full-frame bitmap; caller owns it. */
    public static Bitmap composite(Bitmap originalFrame, Bitmap swappedFace,
                                   float[][] landmarks) throws IOException {
        if (originalFrame == null || originalFrame.isRecycled()
                || swappedFace == null || swappedFace.isRecycled()
                || swappedFace.getWidth() != SIZE || swappedFace.getHeight() != SIZE) {
            throw new IOException("The frame or generated face crop is invalid.");
        }
        Matrix forward = estimateForward(landmarks);
        Matrix inverse = new Matrix();
        if (!forward.invert(inverse)) {
            throw new IOException("Could not map the generated face back to the video frame.");
        }

        Bitmap masked = swappedFace.copy(Bitmap.Config.ARGB_8888, true);
        if (masked == null) throw new IOException("Could not prepare the generated face mask.");
        try {
            Canvas maskCanvas = new Canvas(masked);
            Paint maskPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
            maskPaint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.DST_IN));
            maskPaint.setShader(new RadialGradient(
                    SIZE / 2f, SIZE / 2f, SIZE * 0.70f,
                    new int[]{Color.WHITE, Color.WHITE, Color.TRANSPARENT},
                    new float[]{0f, 0.62f, 1f}, Shader.TileMode.CLAMP));
            maskCanvas.drawRect(0, 0, SIZE, SIZE, maskPaint);

            Bitmap result = originalFrame.copy(Bitmap.Config.ARGB_8888, true);
            if (result == null) throw new IOException("Could not copy the video frame.");
            Canvas canvas = new Canvas(result);
            Paint facePaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
            canvas.drawBitmap(masked, inverse, facePaint);
            return result;
        } finally {
            masked.recycle();
        }
    }

    private static Matrix estimateForward(float[][] points) throws IOException {
        if (points == null || points.length != 5) {
            throw new IOException("Five target-face landmarks are required.");
        }
        double sx = 0, sy = 0, tx = 0, ty = 0;
        for (int i = 0; i < 5; i++) {
            if (points[i] == null || points[i].length < 2
                    || !Float.isFinite(points[i][0]) || !Float.isFinite(points[i][1])) {
                throw new IOException("Target-face landmarks are invalid.");
            }
            sx += points[i][0]; sy += points[i][1];
            tx += TEMPLATE[i][0] * 2.0; ty += TEMPLATE[i][1] * 2.0;
        }
        sx /= 5; sy /= 5; tx /= 5; ty /= 5;
        double dot = 0, cross = 0, norm = 0;
        for (int i = 0; i < 5; i++) {
            double x = points[i][0] - sx, y = points[i][1] - sy;
            double u = TEMPLATE[i][0] * 2.0 - tx;
            double v = TEMPLATE[i][1] * 2.0 - ty;
            dot += x * u + y * v;
            cross += x * v - y * u;
            norm += x * x + y * y;
        }
        if (norm < 1.0e-6) throw new IOException("Target-face landmarks are degenerate.");
        double a = dot / norm, b = cross / norm;
        Matrix matrix = new Matrix();
        matrix.setValues(new float[]{
                (float) a, (float) -b, (float) (tx - a * sx + b * sy),
                (float) b, (float) a, (float) (ty - b * sx - a * sy),
                0f, 0f, 1f
        });
        return matrix;
    }
}
