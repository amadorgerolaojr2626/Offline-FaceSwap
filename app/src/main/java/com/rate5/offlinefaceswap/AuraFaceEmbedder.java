package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.Optional;

/**
 * Experimental AuraFace-v1 identity encoder.
 *
 * Input contract: 112x112 aligned RGB, NCHW, (pixel - 127.5) / 127.5.
 * Returns the raw 512D output. Do not L2-normalize before the GHOST converter:
 * the FaceFusion GHOST path converts the raw embedding, then normalizes the
 * converted vector. Compatibility with crossface_ghost remains unproven.
 */
public final class AuraFaceEmbedder {
    public static final int SIZE = 112;
    public static final int EMBEDDING_SIZE = 512;

    private final OrtEnvironment environment;
    private final OrtSession session;

    public AuraFaceEmbedder(OrtEnvironment environment, OrtSession session) {
        if (environment == null || session == null) {
            throw new IllegalArgumentException("AuraFace runtime and session are required.");
        }
        this.environment = environment;
        this.session = session;
    }

    public float[] extractRawEmbedding(Bitmap alignedFace) throws OrtException, IOException {
        if (alignedFace == null || alignedFace.isRecycled()
                || alignedFace.getWidth() != SIZE || alignedFace.getHeight() != SIZE) {
            throw new IOException("AuraFace requires a valid aligned 112x112 face.");
        }

        int[] pixels = new int[SIZE * SIZE];
        alignedFace.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        int plane = SIZE * SIZE;
        float[] input = new float[3 * plane];
        for (int i = 0; i < pixels.length; i++) {
            int color = pixels[i];
            float red = (color >>> 16) & 0xFF;
            float green = (color >>> 8) & 0xFF;
            float blue = color & 0xFF;
            input[i] = (red - 127.5f) / 127.5f;
            input[plane + i] = (green - 127.5f) / 127.5f;
            input[2 * plane + i] = (blue - 127.5f) / 127.5f;
        }

        try (OnnxTensor tensor = OnnxTensor.createTensor(environment,
                FloatBuffer.wrap(input), new long[]{1, 3, SIZE, SIZE});
             OrtSession.Result outputs = session.run(Collections.singletonMap("data", tensor))) {
            Optional<ai.onnxruntime.OnnxValue> value = outputs.get("1333");
            if (!value.isPresent() || !(value.get().getValue() instanceof float[][])) {
                throw new IOException("AuraFace output 1333 is missing or has an unexpected type.");
            }
            float[][] batch = (float[][]) value.get().getValue();
            if (batch.length != 1 || batch[0].length != EMBEDDING_SIZE) {
                throw new IOException("AuraFace output must contain one 512D embedding.");
            }
            float[] embedding = batch[0].clone();
            for (float component : embedding) {
                if (!Float.isFinite(component)) {
                    throw new IOException("AuraFace returned a non-finite embedding.");
                }
            }
            return embedding;
        }
    }
}
