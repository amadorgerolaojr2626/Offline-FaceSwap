package com.rate5.offlinefaceswap;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Map;

/**
 * Runs a locally supplied ArcFace-compatible ONNX model and applies the
 * matching generator EMAP matrix. Model weights and EMAP are not bundled.
 */
public final class ArcFaceIdentityModel implements AutoCloseable {
    private static final int SIDE = 112;
    private static final int DIM = 512;
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;
    private final String outputName;
    private final boolean inputNchw;

    public ArcFaceIdentityModel(File modelFile) throws Exception {
        if (modelFile == null || !modelFile.isFile() || modelFile.length() == 0) {
            throw new IllegalArgumentException("The local ArcFace ONNX model is missing.");
        }
        environment = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(2);
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        try {
            session = environment.createSession(modelFile.getAbsolutePath(), options);
        } finally {
            options.close();
        }

        if (session.getInputInfo().size() != 1 || session.getOutputNames().size() < 1) {
            session.close();
            throw new IllegalArgumentException("Expected an ArcFace model with one image input.");
        }
        Map.Entry<String, NodeInfo> input = session.getInputInfo().entrySet().iterator().next();
        inputName = input.getKey();
        long[] shape = ((TensorInfo) input.getValue().getInfo()).getShape();
        if (shape.length != 4) {
            session.close();
            throw new IllegalArgumentException("ArcFace input must be a four-dimensional image tensor.");
        }
        boolean nchw = dimensionMatches(shape[1], 3) && dimensionMatches(shape[2], SIDE)
                && dimensionMatches(shape[3], SIDE);
        boolean nhwc = dimensionMatches(shape[1], SIDE) && dimensionMatches(shape[2], SIDE)
                && dimensionMatches(shape[3], 3);
        if (!nchw && !nhwc) {
            session.close();
            throw new IllegalArgumentException("Unsupported ArcFace input shape. Expected 112 x 112 RGB.");
        }
        inputNchw = nchw;
        outputName = session.getOutputNames().iterator().next();
    }

    private static boolean dimensionMatches(long actual, long expected) {
        return actual < 0 || actual == expected;
    }

    /** Input is RGB NHWC, normalized to [-1,1]. Output is L2-normalized 512-D ArcFace vector. */
    public synchronized float[] embed(float[] rgbNhwc) throws Exception {
        if (rgbNhwc == null || rgbNhwc.length != SIDE * SIDE * 3) {
            throw new IllegalArgumentException("ArcFace input must contain 112 x 112 RGB pixels.");
        }
        float[] tensorData = inputNchw ? toNchw(rgbNhwc) : rgbNhwc.clone();
        long[] shape = inputNchw ? new long[]{1, 3, SIDE, SIDE} : new long[]{1, SIDE, SIDE, 3};
        try (OnnxTensor tensor = OnnxTensor.createTensor(
                     environment, FloatBuffer.wrap(tensorData), shape)) {
            Map<String, OnnxTensor> inputs = java.util.Collections.singletonMap(inputName, tensor);
            try (OrtSession.Result result = session.run(inputs)) {
                Object raw = result.get(outputName).orElseThrow(
                        () -> new IllegalStateException("ArcFace did not return an embedding.")
                ).getValue();
                float[] embedding = flattenEmbedding(raw);
                normalize(embedding);
                return embedding;
            }
        }
    }

    /** Applies the 512x512 EMAP matrix extracted from the matching swap model. */
    public static float[] applyGeneratorMapping(float[] normalizedEmbedding, File emapFile) throws Exception {
        if (normalizedEmbedding == null || normalizedEmbedding.length != DIM) {
            throw new IllegalArgumentException("A 512-value ArcFace embedding is required.");
        }
        if (emapFile == null || !emapFile.isFile() || emapFile.length() != DIM * DIM * 4L) {
            throw new IllegalArgumentException("The matching 512 x 512 EMAP matrix is missing or invalid.");
        }
        byte[] bytes = java.nio.file.Files.readAllBytes(emapFile.toPath());
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        float[] mapped = new float[DIM];
        for (int column = 0; column < DIM; column++) {
            double sum = 0;
            for (int row = 0; row < DIM; row++) {
                sum += normalizedEmbedding[row] * buffer.getFloat((row * DIM + column) * 4);
            }
            mapped[column] = (float) sum;
        }
        normalize(mapped);
        return mapped;
    }

    private static float[] toNchw(float[] nhwc) {
        float[] nchw = new float[nhwc.length];
        int plane = SIDE * SIDE;
        for (int y = 0; y < SIDE; y++) {
            for (int x = 0; x < SIDE; x++) {
                int pixel = y * SIDE + x;
                nchw[pixel] = nhwc[pixel * 3];
                nchw[plane + pixel] = nhwc[pixel * 3 + 1];
                nchw[2 * plane + pixel] = nhwc[pixel * 3 + 2];
            }
        }
        return nchw;
    }

    private static float[] flattenEmbedding(Object raw) {
        float[] values;
        if (raw instanceof float[][]) {
            float[][] batch = (float[][]) raw;
            if (batch.length != 1) throw new IllegalStateException("ArcFace returned an invalid batch.");
            values = batch[0].clone();
        } else if (raw instanceof float[]) {
            values = ((float[]) raw).clone();
        } else {
            throw new IllegalStateException("ArcFace returned an unsupported tensor type.");
        }
        if (values.length != DIM) {
            throw new IllegalStateException("ArcFace must return exactly 512 values.");
        }
        return values;
    }

    private static void normalize(float[] vector) {
        double squared = 0;
        for (float value : vector) squared += value * value;
        double norm = Math.sqrt(squared);
        if (!Double.isFinite(norm) || norm < 1e-12) {
            throw new IllegalStateException("The identity embedding is invalid.");
        }
        for (int i = 0; i < vector.length; i++) vector[i] /= (float) norm;
    }

    @Override
    public void close() throws Exception {
        session.close();
    }
}
