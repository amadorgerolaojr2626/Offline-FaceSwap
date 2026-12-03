package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import java.util.Locale;

/** On-device numeric diagnostics only; never stores or exports image pixels. */
public final class FaceSwapDiagnostics {
    private FaceSwapDiagnostics() { }

    /** Pixel-tensor statistics. Only use for image tensors, not identity vectors. */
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

    /** Signed identity embeddings are vectors, so black/white pixel counts do not apply. */
    public static String vectorSummary(String label, float[] values) {
        if (values == null || values.length == 0) return label + ": missing";
        float min = Float.POSITIVE_INFINITY, max = Float.NEGATIVE_INFINITY;
        double sum = 0.0, squared = 0.0;
        int invalid = 0;
        for (float value : values) {
            if (!Float.isFinite(value)) { invalid++; continue; }
            min = Math.min(min, value);
            max = Math.max(max, value);
            sum += value;
            squared += (double) value * value;
        }
        int finite = values.length - invalid;
        if (finite == 0) return label + ": no finite values (" + invalid + " invalid)";
        return String.format(Locale.US,
                "%s vector: length %d, min %.4f, max %.4f, mean %.4f, L2 norm %.4f, invalid %d",
                label, finite, min, max, sum / finite, Math.sqrt(squared), invalid);
    }

    public static String bitmapSummary(String label, Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) return label + ": unavailable";
        int width = bitmap.getWidth(), height = bitmap.getHeight();
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        long luminance = 0;
        int dark = 0;
        for (int pixel : pixels) {
            int y = luminance(pixel);
            luminance += y;
            if (y < 16) dark++;
        }

        // Central crop is a diagnostic estimate of the face area, not a saved mask.
        int left = width / 5, right = width - width / 5;
        int top = height / 6, bottom = height - height / 12;
        long faceLuminance = 0;
        int faceDark = 0, faceCount = 0;
        for (int y = top; y < bottom; y++) {
            for (int x = left; x < right; x++) {
                int value = luminance(pixels[y * width + x]);
                faceLuminance += value;
                if (value < 16) faceDark++;
                faceCount++;
            }
        }
        return String.format(Locale.US,
                "%s: %dx%d, full mean %.1f/255 dark %.1f%%; central-face estimate mean %.1f/255 dark %.1f%%",
                label, width, height, luminance / (double) pixels.length,
                dark * 100.0 / pixels.length, faceLuminance / (double) faceCount,
                faceDark * 100.0 / faceCount);
    }

    private static int luminance(int pixel) {
        int r = (pixel >>> 16) & 255, g = (pixel >>> 8) & 255, b = pixel & 255;
        return (r * 299 + g * 587 + b * 114) / 1000;
    }
}
