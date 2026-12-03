package com.rate5.offlinefaceswap;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.TensorInfo;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;

/**
 * Runs the ReSwapper-style face generator locally.
 *
 * Inputs must already be prepared by the face pipeline:
 * target: RGB float tensor [1, 3, 128, 128], values in [0, 1].
 * source: identity/style embedding float tensor [1, 512].
 *
 * This class performs inference only. It does not decode video, detect faces,
 * create embeddings, or upload media. Those stages are separate local modules.
 */
public final class OnnxFaceSwapModel implements AutoCloseable {
    public static final int FACE_SIZE = 128;
    public static final int EMBEDDING_SIZE = 512;
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String targetInputName;
    private final String sourceInputName;
    private final String outputName;

    public OnnxFaceSwapModel(File modelFile) throws Exception {
        if (modelFile == null || !modelFile.isFile() || modelFile.length() == 0) {
            throw new IllegalArgumentException("The face-swap model file is missing.");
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

        String foundTarget = null;
        String foundSource = null;
        for (Map.Entry<String, NodeInfo> entry : session.getInputInfo().entrySet()) {
            if (!(entry.getValue().getInfo() instanceof TensorInfo)) continue;
            long[] shape = ((TensorInfo) entry.getValue().getInfo()).getShape();
            if (isTargetShape(shape)) foundTarget = entry.getKey();
            else if (isSourceShape(shape)) foundSource = entry.getKey();
        }
        if (foundTarget == null || foundSource == null || session.getOutputNames().isEmpty()) {
            session.close();
            throw new IllegalArgumentException(
                    "Incompatible swap model. Expected RGB 128x128 target and 512-value identity inputs.");
        }
        targetInputName = foundTarget;
        sourceInputName = foundSource;
        outputName = session.getOutputNames().iterator().next();
    }


    private static boolean dimensionMatches(long actual, long expected) {
        return actual < 0 || actual == expected;
    }

    private static boolean isTargetShape(long[] shape) {
        return shape.length == 4 && dimensionMatches(shape[0], 1)
                && dimensionMatches(shape[1], 3)
                && dimensionMatches(shape[2], FACE_SIZE)
                && dimensionMatches(shape[3], FACE_SIZE);
    }

    private static boolean isSourceShape(long[] shape) {
        return shape.length == 2 && dimensionMatches(shape[0], 1)
                && dimensionMatches(shape[1], EMBEDDING_SIZE);
    }

    /**
     * Returns an RGB face tensor [1, 3, 128, 128] with values in [0, 1].
     * Arrays are channel-first (NCHW), matching the exported model.
     */
    public synchronized float[] swapAlignedFace(float[] targetNchw, float[] sourceEmbedding) throws Exception {
        if (targetNchw == null || targetNchw.length != 3 * FACE_SIZE * FACE_SIZE) {
            throw new IllegalArgumentException("Target face must contain 3 x 128 x 128 values.");
        }
        if (sourceEmbedding == null || sourceEmbedding.length != EMBEDDING_SIZE) {
            throw new IllegalArgumentException("Source embedding must contain 512 values.");
        }

        long[] targetShape = {1, 3, FACE_SIZE, FACE_SIZE};
        long[] sourceShape = {1, EMBEDDING_SIZE};

        try (OnnxTensor targetTensor = OnnxTensor.createTensor(
                     environment, FloatBuffer.wrap(targetNchw), targetShape);
             OnnxTensor sourceTensor = OnnxTensor.createTensor(
                     environment, FloatBuffer.wrap(sourceEmbedding), sourceShape)) {
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put(targetInputName, targetTensor);
            inputs.put(sourceInputName, sourceTensor);

            try (OrtSession.Result result = session.run(inputs)) {
                Object value = result.get(outputName).orElseThrow(
                        () -> new IllegalStateException("The model did not return its output tensor.")
                ).getValue();
                float[][][][] batch = (float[][][][]) value;
                if (batch.length != 1 || batch[0].length != 3
                        || batch[0][0].length != FACE_SIZE
                        || batch[0][0][0].length != FACE_SIZE) {
                    throw new IllegalStateException("The model returned an unexpected output shape.");
                }

                float[] flattened = new float[3 * FACE_SIZE * FACE_SIZE];
                int offset = 0;
                for (int channel = 0; channel < 3; channel++) {
                    for (int y = 0; y < FACE_SIZE; y++) {
                        for (int x = 0; x < FACE_SIZE; x++) {
                            flattened[offset++] = batch[0][channel][y][x];
                        }
                    }
                }
                return flattened;
            }
        }
    }

    @Override
    public void close() throws Exception {
        session.close();
    }
}
