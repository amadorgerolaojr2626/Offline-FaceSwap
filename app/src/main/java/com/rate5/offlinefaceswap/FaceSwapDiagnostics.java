package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import java.util.Locale;

/** Small on-device diagnostics for the generated face; never stores image pixels. */
public final class FaceSwapDiagnostics {
    private FaceSwapDiagnostics() { }

    public static String tensorSummary(String label, float[] values) {
        if (values == null || values.length == 0) return label + ": missing";
        float min = Float.POSITIVE_INFINITY, max = Float.NEGATIVE_INFINITY;
        double sum = 0.0;
        int nonFinite = 0, nearBlack = 0, nearWhite = 0;
        for (float value : values) {
            if (!Float.isFinite(value)) { nonFinite++; continue; }
            min = Math.min(min, value);
            max = Math.max(max, value);
            sum += value;
            if (value <= 0.02f) nearBlack++;
            if (value >= 0.98f) nearWhite++;
        }
        int finite = values.length - nonFinite;
        if (finite == 0) return label + ": no finite values (" + nonFinite + " invalid)";
        return String.format(Locale.US,
                "%s: min %.3f, max %.3f, mean %.3f, near-black %.1f%%, near-white %.1f%%, invalid %d",
                label, min, max, sum / finite, nearBlack * 100.0 / finite,
                nearWhite * 100.0 / finite, nonFinite);
    }

    public static String bitmapSummary(String label, Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) return label + ": unavailable";
        int width = bitmap.getWidth(), height = bitmap.getHeight();
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        long luminance = 0;
        int dark = 0;
        for (int pixel : pixels) {
            int r = (pixel >>> 16) & 255, g = (pixel >>> 8) & 255, b = pixel & 255;
            int y = (r * 299 + g * 587 + b * 114) / 1000;
            luminance += y;
            if (y < 16) dark++;
        }
        return String.format(Locale.US, "%s: %dx%d, mean brightness %.1f/255, dark pixels %.1f%%",
                label, width, height, luminance / (double) pixels.length,
                dark * 100.0 / pixels.length);
    }
}
