package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

/**
 * Conservative target-lighting/color adaptation for the GHOST face crop.
 * Uses skin-region YCbCr statistics and allocation-free pixel loops to limit
 * garbage collection and CPU pressure on Android devices.
 */
public final class FaceColorMatcher {
    private static final int SIZE = 256;
    private static final float STRENGTH = 0.72f;

    private FaceColorMatcher() { }

    public static void matchToTarget(Bitmap targetAligned, Bitmap generated) {
        if (targetAligned == null || generated == null
                || targetAligned.isRecycled() || generated.isRecycled()
                || targetAligned.getWidth() != SIZE || targetAligned.getHeight() != SIZE
                || generated.getWidth() != SIZE || generated.getHeight() != SIZE) return;

        int[] target = new int[SIZE * SIZE];
        int[] output = new int[SIZE * SIZE];
        targetAligned.getPixels(target, 0, SIZE, 0, 0, SIZE, SIZE);
        generated.getPixels(output, 0, SIZE, 0, 0, SIZE, SIZE);

        Stats targetStats = collect(target);
        Stats generatedStats = collect(output);
        if (targetStats.count < 180 || generatedStats.count < 180) return;

        float[] scale = new float[3];
        float[] shift = new float[3];
        for (int c = 0; c < 3; c++) {
            float ratio = targetStats.std(c) / Math.max(4f, generatedStats.std(c));
            scale[c] = clamp(ratio, c == 0 ? 0.82f : 0.78f, c == 0 ? 1.22f : 1.25f);
            shift[c] = clamp(targetStats.mean(c) - generatedStats.mean(c) * scale[c],
                    c == 0 ? -20f : -14f, c == 0 ? 20f : 14f);
        }

        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                int i = y * SIZE + x;
                int color = output[i];
                int a = (color >>> 24) & 255;
                int r = (color >>> 16) & 255;
                int g = (color >>> 8) & 255;
                int b = color & 255;

                float yy = 0.299f * r + 0.587f * g + 0.114f * b;
                float cb = 128f - 0.168736f * r - 0.331264f * g + 0.5f * b;
                float cr = 128f + 0.5f * r - 0.418688f * g - 0.081312f * b;
                float skin = skinConfidence(cb, cr, yy, x, y);
                if (skin <= 0f) continue;

                float blend = STRENGTH * skin;
                float adjustedY = yy + (clamp(yy * scale[0] + shift[0], 0f, 255f) - yy) * blend;
                float adjustedCb = cb + (clamp(cb * scale[1] + shift[1], 0f, 255f) - cb) * blend;
                float adjustedCr = cr + (clamp(cr * scale[2] + shift[2], 0f, 255f) - cr) * blend;

                int nr = Math.round(clamp(adjustedY + 1.402f * (adjustedCr - 128f), 0f, 255f));
                int ng = Math.round(clamp(adjustedY - 0.344136f * (adjustedCb - 128f)
                        - 0.714136f * (adjustedCr - 128f), 0f, 255f));
                int nb = Math.round(clamp(adjustedY + 1.772f * (adjustedCb - 128f), 0f, 255f));
                output[i] = (a << 24) | (nr << 16) | (ng << 8) | nb;
            }
        }
        generated.setPixels(output, 0, SIZE, 0, 0, SIZE, SIZE);
    }

    private static Stats collect(int[] pixels) {
        double sumY = 0, sumCb = 0, sumCr = 0;
        double squareY = 0, squareCb = 0, squareCr = 0;
        int count = 0;
        for (int y = 34; y < 224; y++) {
            for (int x = 35; x < 221; x++) {
                float dx = (x - 128f) / 91f;
                float dy = (y - 130f) / 104f;
                if (dx * dx + dy * dy > 1f) continue;
                int color = pixels[y * SIZE + x];
                int r = (color >>> 16) & 255;
                int g = (color >>> 8) & 255;
                int b = color & 255;
                float yy = 0.299f * r + 0.587f * g + 0.114f * b;
                float cb = 128f - 0.168736f * r - 0.331264f * g + 0.5f * b;
                float cr = 128f + 0.5f * r - 0.418688f * g - 0.081312f * b;
                if (skinConfidence(cb, cr, yy, x, y) < 0.55f) continue;
                sumY += yy; sumCb += cb; sumCr += cr;
                squareY += yy * yy; squareCb += cb * cb; squareCr += cr * cr;
                count++;
            }
        }
        return new Stats(sumY, sumCb, sumCr, squareY, squareCb, squareCr, count);
    }

    private static float skinConfidence(float cb, float cr, float luminance, int x, int y) {
        if (luminance < 30f || luminance > 245f) return 0f;
        // Broad chroma envelope; luminance is deliberately not used to assume a
        // particular skin shade, so darker and lighter complexions remain eligible.
        float cbScore = 1f - Math.min(1f, Math.abs(cb - 108f) / 43f);
        float crScore = 1f - Math.min(1f, Math.abs(cr - 153f) / 31f);
        float chroma = cbScore * crScore;
        float dx = (x - 128f) / 112f;
        float dy = (y - 130f) / 126f;
        float faceRegion = dx * dx + dy * dy;
        if (faceRegion > 1.12f) return 0f;
        float regionWeight = faceRegion <= 0.82f ? 1f : (1.12f - faceRegion) / 0.30f;
        return clamp((chroma - 0.06f) / 0.70f, 0f, 1f) * regionWeight;
    }

    private static float clamp(float value, float min, float max) {
        return Math.max(min, Math.min(max, value));
    }

    private static final class Stats {
        final double sumY, sumCb, sumCr, squareY, squareCb, squareCr;
        final int count;
        Stats(double sumY, double sumCb, double sumCr,
              double squareY, double squareCb, double squareCr, int count) {
            this.sumY = sumY; this.sumCb = sumCb; this.sumCr = sumCr;
            this.squareY = squareY; this.squareCb = squareCb; this.squareCr = squareCr;
            this.count = count;
        }
        float mean(int c) {
            double sum = c == 0 ? sumY : c == 1 ? sumCb : sumCr;
            return (float) (sum / Math.max(1, count));
        }
        float std(int c) {
            double sum = c == 0 ? sumY : c == 1 ? sumCb : sumCr;
            double square = c == 0 ? squareY : c == 1 ? squareCb : squareCr;
            double mean = sum / Math.max(1, count);
            return (float) Math.sqrt(Math.max(16d, square / Math.max(1, count) - mean * mean));
        }
    }
}
