package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

/**
 * Conservative target-lighting/color adaptation for the GHOST face crop.
 * Matches skin-region YCbCr statistics from the aligned target crop while
 * leaving eyes, lips, hair and the rest of the generated crop largely intact.
 */
public final class FaceColorMatcher {
    private static final int SIZE = 256;
    private static final float STRENGTH = 0.78f;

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
            scale[c] = clamp(ratio, c == 0 ? 0.78f : 0.72f, c == 0 ? 1.28f : 1.32f);
            shift[c] = clamp(targetStats.mean(c) - generatedStats.mean(c) * scale[c],
                    c == 0 ? -24f : -16f, c == 0 ? 24f : 16f);
        }

        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                int i = y * SIZE + x;
                int color = output[i];
                int a = (color >>> 24) & 255;
                int r = (color >>> 16) & 255;
                int g = (color >>> 8) & 255;
                int b = color & 255;
                float[] ycc = toYcc(r, g, b);
                float skin = skinConfidence(ycc[1], ycc[2], ycc[0], x, y);
                if (skin <= 0f) continue;

                float blend = STRENGTH * skin;
                float yy = ycc[0] + (clamp(ycc[0] * scale[0] + shift[0], 0f, 255f) - ycc[0]) * blend;
                float cb = ycc[1] + (clamp(ycc[1] * scale[1] + shift[1], 0f, 255f) - ycc[1]) * blend;
                float cr = ycc[2] + (clamp(ycc[2] * scale[2] + shift[2], 0f, 255f) - ycc[2]) * blend;
                int[] rgb = fromYcc(yy, cb, cr);
                output[i] = (a << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2];
            }
        }
        generated.setPixels(output, 0, SIZE, 0, 0, SIZE, SIZE);
    }

    private static Stats collect(int[] pixels) {
        double[] sum = new double[3];
        double[] square = new double[3];
        int count = 0;
        for (int y = 34; y < 224; y++) {
            for (int x = 35; x < 221; x++) {
                float dx = (x - 128f) / 91f;
                float dy = (y - 130f) / 104f;
                if (dx * dx + dy * dy > 1f) continue;
                int color = pixels[y * SIZE + x];
                float[] v = toYcc((color >>> 16) & 255, (color >>> 8) & 255, color & 255);
                if (skinConfidence(v[1], v[2], v[0], x, y) < 0.55f) continue;
                for (int c = 0; c < 3; c++) {
                    sum[c] += v[c];
                    square[c] += v[c] * v[c];
                }
                count++;
            }
        }
        return new Stats(sum, square, count);
    }

    private static float skinConfidence(float cb, float cr, float luminance, int x, int y) {
        if (luminance < 35f || luminance > 242f) return 0f;
        float cbScore = 1f - Math.min(1f, Math.abs(cb - 108f) / 38f);
        float crScore = 1f - Math.min(1f, Math.abs(cr - 153f) / 27f);
        float chroma = cbScore * crScore;
        float dx = (x - 128f) / 112f;
        float dy = (y - 130f) / 126f;
        float faceRegion = dx * dx + dy * dy;
        if (faceRegion > 1.12f) return 0f;
        float regionWeight = faceRegion <= 0.82f ? 1f : (1.12f - faceRegion) / 0.30f;
        return clamp((chroma - 0.08f) / 0.72f, 0f, 1f) * regionWeight;
    }

    private static float[] toYcc(int r, int g, int b) {
        return new float[] {
            0.299f * r + 0.587f * g + 0.114f * b,
            128f - 0.168736f * r - 0.331264f * g + 0.5f * b,
            128f + 0.5f * r - 0.418688f * g - 0.081312f * b
        };
    }

    private static int[] fromYcc(float y, float cb, float cr) {
        int r = Math.round(clamp(y + 1.402f * (cr - 128f), 0f, 255f));
        int g = Math.round(clamp(y - 0.344136f * (cb - 128f) - 0.714136f * (cr - 128f), 0f, 255f));
        int b = Math.round(clamp(y + 1.772f * (cb - 128f), 0f, 255f));
        return new int[] { r, g, b };
    }

    private static float clamp(float value, float min, float max) {
        return Math.max(min, Math.min(max, value));
    }

    private static final class Stats {
        final double[] sum;
        final double[] square;
        final int count;
        Stats(double[] sum, double[] square, int count) {
            this.sum = sum; this.square = square; this.count = count;
        }
        float mean(int c) { return (float) (sum[c] / Math.max(1, count)); }
        float std(int c) {
            double mean = sum[c] / Math.max(1, count);
            return (float) Math.sqrt(Math.max(16d, square[c] / Math.max(1, count) - mean * mean));
        }
    }
}
