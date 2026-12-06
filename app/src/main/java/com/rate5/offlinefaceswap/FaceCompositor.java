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
import android.graphics.RadialGradient;
import android.graphics.Shader;

import java.io.IOException;

/** Maps a GHOST 256x256 face crop back into the original frame. */
public final class FaceCompositor {
    private static final int SIZE = 256;
    private static final float[][] TEMPLATE = {
        {39.7300f, 51.1380f}, {72.2700f, 51.1380f}, {56.0000f, 68.4930f},
        {42.4630f, 87.0100f}, {69.5370f, 87.0100f}
    };
    private FaceCompositor() { }

    public static Bitmap composite(Bitmap original, Bitmap swapped, float[][] landmarks5)
            throws IOException {
        return composite(original, swapped, landmarks5, null, null);
    }

    public static Bitmap composite(Bitmap original, Bitmap swapped, float[][] landmarks5,
                                   float[][] landmarks68) throws IOException {
        return composite(original, swapped, landmarks5, landmarks68, null);
    }

    /** Prefer the 3D mesh oval; retain 68-point and radial fallbacks for safety. */
    public static Bitmap composite(Bitmap original, Bitmap swapped, float[][] landmarks5,
                                   float[][] landmarks68, float[][] meshOval) throws IOException {
        if (original == null || original.isRecycled() || swapped == null || swapped.isRecycled()
                || swapped.getWidth() != SIZE || swapped.getHeight() != SIZE) {
            throw new IOException("The frame or generated face crop is invalid.");
        }
        Matrix forward = estimateForward(landmarks5);
        Matrix inverse = new Matrix();
        if (!forward.invert(inverse)) throw new IOException("Could not map the generated face back into the frame.");

        Bitmap masked = swapped.copy(Bitmap.Config.ARGB_8888, true);
        if (masked == null) throw new IOException("Could not prepare the generated face mask.");
        try {
            Canvas maskCanvas = new Canvas(masked);
            if (isValidContour(meshOval, 20)) {
                drawContourMask(maskCanvas, forward, meshOval);
            } else if (isValid68(landmarks68)) {
                drawLandmarkMask(maskCanvas, forward, landmarks68);
            } else {
                drawFallbackMask(maskCanvas);
            }
            Bitmap result = original.copy(Bitmap.Config.ARGB_8888, true);
            if (result == null) throw new IOException("Could not copy the target frame.");
            new Canvas(result).drawBitmap(masked, inverse,
                    new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG));
            return result;
        } finally {
            masked.recycle();
        }
    }

    private static boolean isValidContour(float[][] points, int min) {
        if (points == null || points.length < min) return false;
        for (float[] p : points) if (p == null || p.length < 2
                || !Float.isFinite(p[0]) || !Float.isFinite(p[1])) return false;
        return true;
    }

    private static void drawContourMask(Canvas canvas, Matrix frameToCrop, float[][] points) {
        float[] mapped = new float[points.length * 2];
        for (int i = 0; i < points.length; i++) {
            mapped[i * 2] = points[i][0]; mapped[i * 2 + 1] = points[i][1];
        }
        frameToCrop.mapPoints(mapped);
        Path path = new Path();
        path.moveTo(mapped[0], mapped[1]);
        for (int i = 1; i < points.length; i++) path.lineTo(mapped[i * 2], mapped[i * 2 + 1]);
        path.close();
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setColor(Color.WHITE);
        paint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.DST_IN));
        paint.setMaskFilter(new BlurMaskFilter(3.0f, BlurMaskFilter.Blur.NORMAL));
        canvas.drawPath(path, paint);
    }

    private static void drawFallbackMask(Canvas canvas) {
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.DST_IN));
        paint.setShader(new RadialGradient(SIZE / 2f, SIZE / 2f, SIZE * 0.70f,
            new int[]{Color.WHITE, Color.WHITE, Color.TRANSPARENT},
            new float[]{0f, 0.62f, 1f}, Shader.TileMode.CLAMP));
        canvas.drawRect(0, 0, SIZE, SIZE, paint);
    }

    private static boolean isValid68(float[][] points) {
        if (points == null || points.length != 68) return false;
        for (float[] p : points) if (p == null || p.length < 2
                || !Float.isFinite(p[0]) || !Float.isFinite(p[1])) return false;
        return true;
    }

    private static void drawLandmarkMask(Canvas canvas, Matrix frameToCrop, float[][] points) {
        float[] mapped = new float[136];
        for (int i = 0; i < 68; i++) {
            mapped[i * 2] = points[i][0]; mapped[i * 2 + 1] = points[i][1];
        }
        frameToCrop.mapPoints(mapped);
        Path contour = new Path();
        contour.moveTo(mapped[0], mapped[1]);
        for (int i = 1; i <= 16; i++) contour.lineTo(mapped[i * 2], mapped[i * 2 + 1]);
        for (int i = 26; i >= 17; i--) contour.lineTo(mapped[i * 2], mapped[i * 2 + 1]);
        float bx = 0f, by = 0f;
        for (int i = 17; i <= 26; i++) { bx += mapped[i * 2]; by += mapped[i * 2 + 1]; }
        bx /= 10f; by /= 10f;
        float jawY = (mapped[17] + mapped[1] + mapped[33]) / 3f;
        float lift = Math.max(10f, Math.min(42f, (jawY - by) * 0.42f));
        contour.lineTo(mapped[34], mapped[35] - lift);
        contour.quadTo(bx, by - lift * 1.25f, mapped[52], mapped[53] - lift);
        contour.close();
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setColor(Color.WHITE);
        paint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.DST_IN));
        paint.setMaskFilter(new BlurMaskFilter(3.5f, BlurMaskFilter.Blur.NORMAL));
        canvas.drawPath(contour, paint);
    }

    private static Matrix estimateForward(float[][] points) throws IOException {
        if (points == null || points.length != 5) throw new IOException("Five target-face landmarks are required.");
        double sx=0, sy=0, tx=0, ty=0;
        for (int i=0;i<5;i++) {
            if (points[i]==null || points[i].length<2 || !Float.isFinite(points[i][0]) || !Float.isFinite(points[i][1]))
                throw new IOException("Target-face landmarks are invalid.");
            sx+=points[i][0]; sy+=points[i][1]; tx+=TEMPLATE[i][0]*2.0; ty+=TEMPLATE[i][1]*2.0;
        }
        sx/=5; sy/=5; tx/=5; ty/=5;
        double dot=0, cross=0, norm=0;
        for(int i=0;i<5;i++) {
            double x=points[i][0]-sx, y=points[i][1]-sy;
            double u=TEMPLATE[i][0]*2.0-tx, v=TEMPLATE[i][1]*2.0-ty;
            dot+=x*u+y*v; cross+=x*v-y*u; norm+=x*x+y*y;
        }
        if(norm<1.0e-6) throw new IOException("Target-face landmarks are degenerate.");
        double a=dot/norm, b=cross/norm;
        Matrix matrix=new Matrix();
        matrix.setValues(new float[]{(float)a,(float)-b,(float)(tx-a*sx+b*sy),
            (float)b,(float)a,(float)(ty-b*sx-a*sy),0f,0f,1f});
        return matrix;
    }
}
