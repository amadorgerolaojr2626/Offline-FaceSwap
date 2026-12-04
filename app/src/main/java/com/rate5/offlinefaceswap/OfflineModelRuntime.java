package com.rate5.offlinefaceswap;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.io.IOException;

/**
 * Local ONNX Runtime bootstrap.
 *
 * This class only opens and validates an ONNX model session. It is not itself
 * a face detector or face-swapper. A complete pipeline still needs licensed
 * detector, landmark, identity-embedding and swapper models plus preprocessing,
 * alignment, compositing and video encoding.
 */
public final class OfflineModelRuntime {
    public static final String MODEL_DIRECTORY = "models";

    private static volatile OrtEnvironment environment;

    private OfflineModelRuntime() { }

    /**
     * Returns the app-private model directory. Models placed here are never
     * exposed through shared storage by this helper.
     */
    public static File getModelDirectory(File appFilesDirectory) throws IOException {
        File directory = new File(appFilesDirectory, MODEL_DIRECTORY);
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IOException("Could not create the private model directory.");
        }
        if (!directory.isDirectory()) {
            throw new IOException("The model path is not a directory.");
        }
        return directory;
    }

    /**
     * Opens a CPU-capable ONNX session after checking the model's pinned SHA-256.
     * The expected digest must come from a reviewed model manifest, never user input.
     * The caller owns the returned session and must close it when finished.
     */
    public static OrtSession openVerifiedCpuSession(File modelFile, String expectedSha256)
            throws OrtException, IOException {
        ModelFileVerifier.verifySha256(modelFile, expectedSha256);
        return openCpuSession(modelFile);
    }

    /**
     * Opens a CPU-capable ONNX session from an app-private model file.
     * Prefer openVerifiedCpuSession for downloaded model assets.
     * The caller owns the returned session and must close it when finished.
     */
    public static OrtSession openCpuSession(File modelFile) throws OrtException, IOException {
        if (modelFile == null || !modelFile.isFile() || modelFile.length() == 0) {
            throw new IOException("The ONNX model file is missing or empty.");
        }

        OrtEnvironment ort = getEnvironment();
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            int available = Runtime.getRuntime().availableProcessors();
            options.setIntraOpNumThreads(Math.max(1, Math.min(4, available)));
            return ort.createSession(modelFile.getAbsolutePath(), options);
        }
    }

    private static OrtEnvironment getEnvironment() {
        OrtEnvironment current = environment;
        if (current == null) {
            synchronized (OfflineModelRuntime.class) {
                current = environment;
                if (current == null) {
                    current = OrtEnvironment.getEnvironment();
                    environment = current;
                }
            }
        }
        return current;
    }
}
