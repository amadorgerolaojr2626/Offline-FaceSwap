package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * YuNet 2023mar detector using the pinned float32 ONNX model.
 *
 * Input is a Bitmap in Android ARGB_8888. The model receives BGR NCHW values
 * in the 0..255 range (no normalization). The 640x640 letterbox padding is
 * added on the right/bottom, matching OpenCV FaceDetectorYN's pad convention.
 *
 * Landmark arrays returned here are reordered for FaceAligner:
 * left eye, right eye, nose, left mouth corner, right mouth corner.
 */
public final class YuNetFaceDetector implements AutoCloseable {
    public static final int INPUT_SIZE = 640;
    private static final int[] STRIDES = {8, 16, 32};
    private static final float SCORE_THRESHOLD = 0.75f;
    private static final float NMS_THRESHOLD = 0.30f;
    private static final int TOP_K = 5000;

    private final OrtEnvironment environment;
    private final OrtSession session;

    public static final class Face {
        public final float x;
        public final float y;
        public final float width;
        public final float height;
        public final float score;
        /** Five points in FaceAligner order: left eye, right eye, nose, left mouth, right mouth. */
        public final float[][] landmarks;

        private Face(float x, float y, float width, float height, float score, float[][] landmarks) {
            this.x = x;
            this.y = y;
            this.width = width;
            this.height = height;
            this.score = score;
            this.landmarks = landmarks;
        }
    }

    public YuNetFaceDetector(OrtEnvironment environment, OrtSession session) {
        if (environment == null || session == null) {
            throw new IllegalArgumentException("YuNet runtime and session are required.");
        }
        this.environment = environment;
        this.session = session;
    }

    public List<Face> detect(Bitmap bitmap) throws OrtException, IOException {
        if (bitmap == null || bitmap.isRecycled()) {
            throw new IOException("The image for face detection is unavailable.");
        }

        int originalWidth = bitmap.getWidth();
        int originalHeight = bitmap.getHeight();
        float scale = Math.min(INPUT_SIZE / (float) originalWidth,
                INPUT_SIZE / (float) originalHeight);
        int resizedWidth = Math.max(1, Math.min(INPUT_SIZE, Math.round(originalWidth * scale)));
        int resizedHeight = Math.max(1, Math.min(INPUT_SIZE, Math.round(originalHeight * scale)));

        Bitmap resized = Bitmap.createScaledBitmap(bitmap, resizedWidth, resizedHeight, true);
        try {
            float[] input = toBgrNchw(resized);
            try (OnnxTensor tensor = OnnxTensor.createTensor(environment,
                    FloatBuffer.wrap(input), new long[]{1, 3, INPUT_SIZE, INPUT_SIZE});
                 OrtSession.Result outputs = session.run(Collections.singletonMap("input", tensor))) {

                List<Face> candidates = new ArrayList<>();
                for (int level = 0; level < STRIDES.length; level++) {
                    int stride = STRIDES[level];
                    int cols = INPUT_SIZE / stride;
                    int rows = INPUT_SIZE / stride;

                    float[][][] cls = output3d(outputs, "cls_" + stride);
                    float[][][] obj = output3d(outputs, "obj_" + stride);
                    float[][][] bbox = output3d(outputs, "bbox_" + stride);
                    float[][][] kps = output3d(outputs, "kps_" + stride);

                    if (cls[0].length != rows * cols || obj[0].length != rows * cols
                            || bbox[0].length != rows * cols || kps[0].length != rows * cols) {
                        throw new IOException("YuNet output shape does not match stride " + stride + ".");
                    }

                    for (int row = 0; row < rows; row++) {
                        for (int col = 0; col < cols; col++) {
                            int index = row * cols + col;
                            float classScore = clamp01(cls[0][index][0]);
                            float objectScore = clamp01(obj[0][index][0]);
                            float score = (float) Math.sqrt(classScore * objectScore);
                            if (!Float.isFinite(score) || score < SCORE_THRESHOLD) continue;

                            float centerX = (col + bbox[0][index][0]) * stride;
                            float centerY = (row + bbox[0][index][1]) * stride;
                            float width = (float) Math.exp(bbox[0][index][2]) * stride;
                            float height = (float) Math.exp(bbox[0][index][3]) * stride;
                            if (!Float.isFinite(centerX) || !Float.isFinite(centerY)
                                    || !Float.isFinite(width) || !Float.isFinite(height)
                                    || width <= 0 || height <= 0) continue;

                            float x = (centerX - width / 2f) / scale;
                            float y = (centerY - height / 2f) / scale;
                            width /= scale;
                            height /= scale;

                            // YuNet keypoint order: right eye, left eye, nose,
                            // right mouth corner, left mouth corner.
                            float[][] points = new float[5][2];
                            for (int point = 0; point < 5; point++) {
                                float px = (kps[0][index][point * 2] + col) * stride / scale;
                                float py = (kps[0][index][point * 2 + 1] + row) * stride / scale;
                                points[point][0] = px;
                                points[point][1] = py;
                            }
                            float[][] alignerOrder = {
                                    points[1], points[0], points[2], points[4], points[3]
                            };
                            candidates.add(new Face(x, y, width, height, score, alignerOrder));
                        }
                    }
                }
                return suppress(candidates);
            }
        } finally {
            if (resized != bitmap && !resized.isRecycled()) resized.recycle();
        }
    }

    private static float[][][] output3d(OrtSession.Result outputs, String name)
            throws OrtException, IOException {
        Optional<ai.onnxruntime.OnnxValue> value = outputs.get(name);
        if (!value.isPresent()) throw new IOException("YuNet output is missing: " + name);
        Object raw = value.get().getValue();
        if (!(raw instanceof float[][][])) {
            throw new IOException("YuNet output is not float32: " + name);
        }
        return (float[][][]) raw;
    }

    private static float[] toBgrNchw(Bitmap bitmap) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);

        float[] tensor = new float[3 * INPUT_SIZE * INPUT_SIZE];
        int plane = INPUT_SIZE * INPUT_SIZE;
        for (int y = 0; y < height; y++) {
            int row = y * width;
            int outRow = y * INPUT_SIZE;
            for (int x = 0; x < width; x++) {
                int color = pixels[row + x];
                int index = outRow + x;
                tensor[index] = color & 0xFF;                 // B
                tensor[plane + index] = (color >>> 8) & 0xFF; // G
                tensor[2 * plane + index] = (color >>> 16) & 0xFF; // R
            }
        }
        return tensor;
    }

    private static float clamp01(float value) {
        return Math.max(0f, Math.min(1f, value));
    }

    private static List<Face> suppress(List<Face> candidates) {
        candidates.sort(Comparator.comparingDouble((Face face) -> face.score).reversed());
        List<Face> kept = new ArrayList<>();
        for (Face candidate : candidates) {
            boolean overlaps = false;
            for (Face prior : kept) {
                if (intersectionOverUnion(candidate, prior) > NMS_THRESHOLD) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                kept.add(candidate);
                if (kept.size() >= TOP_K) break;
            }
        }
        return kept;
    }

    private static float intersectionOverUnion(Face a, Face b) {
        float left = Math.max(a.x, b.x);
        float top = Math.max(a.y, b.y);
        float right = Math.min(a.x + a.width, b.x + b.width);
        float bottom = Math.min(a.y + a.height, b.y + b.height);
        float intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
        float union = a.width * a.height + b.width * b.height - intersection;
        return union <= 0 ? 0 : intersection / union;
    }

    @Override
    public void close() {
        // The caller owns the OrtSession and OrtEnvironment lifecycle.
    }
}
