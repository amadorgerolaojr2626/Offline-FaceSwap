package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * Experimental FaceFusion-compatible GHOST 256 ONNX inference wrapper.
 * The result is a generated aligned face crop only; compositing, temporal
 * consistency and MP4 encoding remain separate unfinished stages.
 */
public final class GhostFaceSwapper {
    public static final int SIZE = 256;
    private static final int EMBEDDING_SIZE = 512;

    private final OrtEnvironment environment;
    private final OrtSession session;

    public GhostFaceSwapper(OrtEnvironment environment, OrtSession session) {
        if (environment == null || session == null) {
            throw new IllegalArgumentException("GHOST runtime and session are required.");
        }
        this.environment = environment;
        this.session = session;
    }

    /** Caller owns the returned bitmap. Input bitmap is not modified. */
    public Bitmap swapAlignedFace(Bitmap alignedTarget, float[] convertedSourceEmbedding)
            throws OrtException, IOException {
        if (alignedTarget == null || alignedTarget.isRecycled()
                || alignedTarget.getWidth() != SIZE || alignedTarget.getHeight() != SIZE) {
            throw new IOException("GHOST requires a valid aligned 256x256 target face.");
        }
        if (convertedSourceEmbedding == null
                || convertedSourceEmbedding.length != EMBEDDING_SIZE) {
            throw new IOException("GHOST requires one converted 512D source embedding.");
        }
        for (float value : convertedSourceEmbedding) {
            if (!Float.isFinite(value)) {
                throw new IOException("The converted source embedding is invalid.");
            }
        }

        float[] target = imageToNchw(alignedTarget);
        Map<String, OnnxTensor> inputs = new HashMap<>();
        try (OnnxTensor targetTensor = OnnxTensor.createTensor(environment,
                    FloatBuffer.wrap(target), new long[]{1, 3, SIZE, SIZE});
             OnnxTensor sourceTensor = OnnxTensor.createTensor(environment,
                    FloatBuffer.wrap(convertedSourceEmbedding.clone()),
                    new long[]{1, EMBEDDING_SIZE})) {
            inputs.put("target", targetTensor);
            inputs.put("source", sourceTensor);
            try (OrtSession.Result outputs = session.run(inputs)) {
                Set<String> outputNames = session.getOutputNames();
                if (outputNames.isEmpty()) throw new IOException("GHOST model exposes no output tensor.");
                Object raw = outputs.get(outputNames.iterator().next()).get().getValue();
                if (!(raw instanceof float[][][][])) {
                    throw new IOException("GHOST output 0 is missing or has an unexpected type.");
                }
                float[][][][] batch = (float[][][][]) raw;
                if (batch.length != 1 || batch[0].length != 3
                        || batch[0][0].length != SIZE || batch[0][0][0].length != SIZE) {
                    throw new IOException("GHOST output must have shape [1,3,256,256].");
                }
                return nchwToBitmap(batch[0]);
            }
        }
    }

    private static float[] imageToNchw(Bitmap bitmap) {
        int[] pixels = new int[SIZE * SIZE];
        bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        int plane = SIZE * SIZE;
        float[] tensor = new float[3 * plane];
        for (int i = 0; i < pixels.length; i++) {
            int color = pixels[i];
            tensor[i] = (((color >>> 16) & 0xFF) / 255.0f) * 2.0f - 1.0f;
            tensor[plane + i] = (((color >>> 8) & 0xFF) / 255.0f) * 2.0f - 1.0f;
            tensor[2 * plane + i] = ((color & 0xFF) / 255.0f) * 2.0f - 1.0f;
        }
        return tensor;
    }

    private static Bitmap nchwToBitmap(float[][][] chw) throws IOException {
        Bitmap output = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888);
        int[] pixels = new int[SIZE * SIZE];
        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                float red = chw[0][y][x];
                float green = chw[1][y][x];
                float blue = chw[2][y][x];
                if (!Float.isFinite(red) || !Float.isFinite(green) || !Float.isFinite(blue)) {
                    output.recycle();
                    throw new IOException("GHOST returned non-finite image pixels.");
                }
                int r = toByte((red + 1.0f) * 127.5f);
                int g = toByte((green + 1.0f) * 127.5f);
                int b = toByte((blue + 1.0f) * 127.5f);
                pixels[y * SIZE + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
        output.setPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        return output;
    }

    private static int toByte(float value) {
        return Math.max(0, Math.min(255, Math.round(value)));
    }
}
