package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.Set;

/**
 * FaceFusion-compatible ArcFace w600k_r50 identity encoder.
 * Input: 112x112 aligned RGB bitmap converted to BGR NCHW in [-1, 1].
 * The raw (not normalized) 512D vector is passed to crossface_ghost.
 */
public final class ArcFaceEmbedder {
    public static final int SIZE = 112;
    public static final int EMBEDDING_SIZE = 512;

    private final OrtEnvironment environment;
    private final OrtSession session;

    public ArcFaceEmbedder(OrtEnvironment environment, OrtSession session) {
        if (environment == null || session == null) {
            throw new IllegalArgumentException("ArcFace runtime and session are required.");
        }
        this.environment = environment;
        this.session = session;
    }

    public float[] extractRawEmbedding(Bitmap alignedFace) throws OrtException, IOException {
        if (alignedFace == null || alignedFace.isRecycled()
                || alignedFace.getWidth() != SIZE || alignedFace.getHeight() != SIZE) {
            throw new IOException("ArcFace requires a valid aligned 112x112 face.");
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
            // FaceFusion converts RGB crops to BGR before NCHW normalization.
            input[i] = (blue - 127.5f) / 127.5f;
            input[plane + i] = (green - 127.5f) / 127.5f;
            input[2 * plane + i] = (red - 127.5f) / 127.5f;
        }

        Set<String> outputNames = session.getOutputNames();
        if (outputNames.isEmpty()) {
            throw new IOException("ArcFace model exposes no output tensor.");
        }

        try (OnnxTensor tensor = OnnxTensor.createTensor(environment,
                FloatBuffer.wrap(input), new long[]{1, 3, SIZE, SIZE});
             OrtSession.Result outputs = session.run(Collections.singletonMap("input", tensor))) {
            Object raw = outputs.get(outputNames.iterator().next()).get().getValue();
            if (!(raw instanceof float[][])) {
                throw new IOException("ArcFace output is not a float32 embedding.");
            }
            float[][] batch = (float[][]) raw;
            if (batch.length != 1 || batch[0].length != EMBEDDING_SIZE) {
                throw new IOException("ArcFace output must contain one 512D embedding.");
            }
            float[] embedding = batch[0].clone();
            for (float component : embedding) {
                if (!Float.isFinite(component)) {
                    throw new IOException("ArcFace returned a non-finite embedding.");
                }
            }
            return embedding;
        }
    }
}
