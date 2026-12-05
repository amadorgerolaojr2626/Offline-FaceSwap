package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.lang.reflect.Array;
import java.nio.FloatBuffer;
import java.util.Collections;

/**
 * FaceFusion-compatible 2DFAN4 68-point landmark inference.
 * The five-point YuNet geometry remains the GHOST alignment source.
 */
public final class FaceLandmarker68 {
    private static final int SIZE = 256;
    private static final float FACE_SPAN = 195f;
    private static final float MIN_SCORE = 0.45f;

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;

    public FaceLandmarker68(OrtEnvironment environment, OrtSession session) throws IOException, OrtException {
        if (environment == null || session == null) {
            throw new IllegalArgumentException("2DFAN4 runtime and session are required.");
        }
        this.environment = environment;
        this.session = session;
        if (session.getInputInfo().isEmpty() || session.getOutputInfo().size() < 2) {
            throw new IOException("2DFAN4 model has unexpected input/output metadata.");
        }
        inputName = session.getInputInfo().keySet().iterator().next();
    }

    /**
     * Returns 68 points in original-frame pixel coordinates, or null when
     * model confidence/geometry is unreliable (the compositor then uses fallback).
     */
    public float[][] detect(Bitmap frame, YuNetFaceDetector.Face face) throws OrtException, IOException {
        if (frame == null || frame.isRecycled() || face == null) return null;
        float span = Math.max(face.width, face.height);
        if (!Float.isFinite(span) || span < 12f) return null;

        float scale = FACE_SPAN / span;
        float centerX = face.x + face.width * 0.5f;
        float centerY = face.y + face.height * 0.5f;
        float roll = 0f;
        if (face.landmarks != null && face.landmarks.length >= 2) {
            float dx = face.landmarks[1][0] - face.landmarks[0][0];
            float dy = face.landmarks[1][1] - face.landmarks[0][1];
            if (Float.isFinite(dx) && Float.isFinite(dy) && Math.abs(dx) + Math.abs(dy) > 1f) {
                roll = (float) Math.atan2(dy, dx);
            }
        }
        // Rotate the crop to level the eyes, matching FaceFusion face-angle correction.
        float theta = -roll;
        float cos = (float) Math.cos(theta);
        float sin = (float) Math.sin(theta);
        float a = scale * cos;
        float b = -scale * sin;
        float c = scale * sin;
        float d = scale * cos;
        float translateX = SIZE * 0.5f - a * centerX - b * centerY;
        float translateY = SIZE * 0.5f - c * centerX - d * centerY;

        Bitmap crop = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888);
        try {
            Canvas canvas = new Canvas(crop);
            canvas.drawColor(Color.BLACK);
            Matrix transform = new Matrix();
            transform.setValues(new float[]{
                    a, b, translateX,
                    c, d, translateY,
                    0f, 0f, 1f
            });
            Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
            canvas.drawBitmap(frame, transform, paint);

            float[] input = toRgbNchw(crop);
            try (OnnxTensor tensor = OnnxTensor.createTensor(environment,
                    FloatBuffer.wrap(input), new long[]{1, 3, SIZE, SIZE});
                 OrtSession.Result outputs = session.run(Collections.singletonMap(inputName, tensor))) {
                // ONNX output order is prediction first, then the 68 heatmaps.
                float[] prediction = flatten(outputs.get(0).getValue());
                float[] heatmap = flatten(outputs.get(1).getValue());
                if (prediction.length < 68 * 3 || heatmap.length < 68 * 64 * 64) return null;

                float score = meanHeatmapPeak(heatmap);
                if (!Float.isFinite(score) || score < MIN_SCORE) return null;

                // Fail closed when the mouth region is not confidently localized.
                // This is a safety gate for partial occlusion (food, hands, utensils),
                // not an object detector: uncertain frames are left unchanged by the caller.
                if (!mouthLandmarksReliable(heatmap)) return null;

                float[][] points = new float[68][2];
                for (int i = 0; i < 68; i++) {
                    float cropX = prediction[i * 3] * 4f;
                    float cropY = prediction[i * 3 + 1] * 4f;
                    if (!Float.isFinite(cropX) || !Float.isFinite(cropY)
                            || cropX < -24f || cropX > SIZE + 24f
                            || cropY < -24f || cropY > SIZE + 24f) return null;
                    float rotatedX = cropX - SIZE * 0.5f;
                    float rotatedY = cropY - SIZE * 0.5f;
                    float unrotatedX = (float) (Math.cos(roll) * rotatedX - Math.sin(roll) * rotatedY) + SIZE * 0.5f;
                    float unrotatedY = (float) (Math.sin(roll) * rotatedX + Math.cos(roll) * rotatedY) + SIZE * 0.5f;
                    points[i][0] = (unrotatedX - SIZE * 0.5f) / scale + centerX;
                    points[i][1] = (unrotatedY - SIZE * 0.5f) / scale + centerY;
                    if (!Float.isFinite(points[i][0]) || !Float.isFinite(points[i][1])) return null;
                }
                return points;
            }
        } finally {
            if (!crop.isRecycled()) crop.recycle();
        }
    }

    private static float[] toRgbNchw(Bitmap bitmap) {
        int[] pixels = new int[SIZE * SIZE];
        bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        float[] data = new float[3 * SIZE * SIZE];
        int plane = SIZE * SIZE;
        for (int i = 0; i < pixels.length; i++) {
            int color = pixels[i];
            // FaceFusion converts its RGB frame directly to float32 NCHW / 255.
            data[i] = ((color >>> 16) & 255) / 255f;
            data[plane + i] = ((color >>> 8) & 255) / 255f;
            data[2 * plane + i] = (color & 255) / 255f;
        }
        return data;
    }

    private static float[] flatten(Object value) throws IOException {
        if (value == null || !value.getClass().isArray()) {
            throw new IOException("2DFAN4 output is not an array.");
        }
        int length = count(value);
        float[] result = new float[length];
        int[] offset = {0};
        copyFloats(value, result, offset);
        return result;
    }

    private static int count(Object value) {
        if (value == null || !value.getClass().isArray()) return 1;
        int total = 0;
        for (int i = 0; i < Array.getLength(value); i++) total += count(Array.get(value, i));
        return total;
    }

    private static void copyFloats(Object value, float[] output, int[] offset) throws IOException {
        if (value == null) throw new IOException("2DFAN4 output contains null data.");
        if (!value.getClass().isArray()) {
            if (!(value instanceof Number)) throw new IOException("2DFAN4 output is not numeric.");
            output[offset[0]++] = ((Number) value).floatValue();
            return;
        }
        for (int i = 0; i < Array.getLength(value); i++) {
            copyFloats(Array.get(value, i), output, offset);
        }
    }

    private static boolean mouthLandmarksReliable(float[] heatmap) {
        if (heatmap.length < 68 * 64 * 64) return false;
        final int area = 64 * 64;
        // 2DFAN4 landmark indices 48-67 describe the outer and inner lips.
        for (int point = 48; point < 68; point++) {
            float peak = Float.NEGATIVE_INFINITY;
            int start = point * area;
            for (int i = 0; i < area; i++) {
                peak = Math.max(peak, heatmap[start + i]);
            }
            if (!Float.isFinite(peak) || peak < MIN_SCORE) return false;
        }
        return true;
    }

    private static float meanHeatmapPeak(float[] heatmap) {
        if (heatmap.length < 68 * 64 * 64) return 0f;
        double sum = 0;
        int area = 64 * 64;
        for (int point = 0; point < 68; point++) {
            float max = Float.NEGATIVE_INFINITY;
            int start = point * area;
            for (int i = 0; i < area; i++) max = Math.max(max, heatmap[start + i]);
            sum += max;
        }
        return (float) (sum / 68.0);
    }
}
