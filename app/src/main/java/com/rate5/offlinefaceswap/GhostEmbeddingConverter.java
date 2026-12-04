package com.rate5.offlinefaceswap;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.Set;

/**
 * Runs FaceFusion's crossface_ghost embedding converter.
 *
 * The converter accepts a raw 512D source embedding. Its 512D output is
 * L2-normalized here, matching the documented FaceFusion GHOST preparation.
 * The input must be the raw matching ArcFace w600k_r50 embedding.
 */
public final class GhostEmbeddingConverter {
    public static final int EMBEDDING_SIZE = 512;

    private final OrtEnvironment environment;
    private final OrtSession session;

    public GhostEmbeddingConverter(OrtEnvironment environment, OrtSession session) {
        if (environment == null || session == null) {
            throw new IllegalArgumentException("GHOST converter runtime and session are required.");
        }
        this.environment = environment;
        this.session = session;
    }

    public float[] convertAndNormalize(float[] rawEmbedding)
            throws OrtException, IOException {
        if (rawEmbedding == null || rawEmbedding.length != EMBEDDING_SIZE) {
            throw new IOException("The GHOST converter requires a 512D source embedding.");
        }
        for (float component : rawEmbedding) {
            if (!Float.isFinite(component)) {
                throw new IOException("The source embedding contains a non-finite value.");
            }
        }

        try (OnnxTensor tensor = OnnxTensor.createTensor(environment,
                FloatBuffer.wrap(rawEmbedding.clone()), new long[]{1, EMBEDDING_SIZE});
             OrtSession.Result outputs = session.run(Collections.singletonMap("input", tensor))) {
            Set<String> outputNames = session.getOutputNames();
            if (outputNames.isEmpty()) throw new IOException("GHOST converter exposes no output tensor.");
            Object raw = outputs.get(outputNames.iterator().next()).get().getValue();
            if (!(raw instanceof float[][])) {
                throw new IOException("GHOST converter output is missing or has an unexpected type.");
            }
            float[][] batch = (float[][]) raw;
            if (batch.length != 1 || batch[0].length != EMBEDDING_SIZE) {
                throw new IOException("GHOST converter output must be one 512D vector.");
            }

            float[] converted = batch[0].clone();
            double squaredNorm = 0.0;
            for (float component : converted) {
                if (!Float.isFinite(component)) {
                    throw new IOException("GHOST converter returned a non-finite value.");
                }
                squaredNorm += (double) component * component;
            }
            double norm = Math.sqrt(squaredNorm);
            if (!Double.isFinite(norm) || norm < 1.0e-12) {
                throw new IOException("GHOST converter returned a zero-length embedding.");
            }
            for (int i = 0; i < converted.length; i++) {
                converted[i] = (float) (converted[i] / norm);
            }
            return converted;
        }
    }
}
