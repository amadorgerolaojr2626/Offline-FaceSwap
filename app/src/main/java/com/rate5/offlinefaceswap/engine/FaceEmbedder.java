package com.rate5.offlinefaceswap.engine;

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;

import java.io.File;
import java.nio.FloatBuffer;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/**
 * Face embedder to extract face features using ONNX model
 */
public class FaceEmbedder {
    private static final String TAG = "FaceEmbedder";
    private static final int INPUT_SIZE = 112;
    
    private OrtEnvironment env;
    private OrtSession session;
    private Context context;

    public FaceEmbedder(Context context) {
        this.context = context;
        this.env = OrtEnvironment.getEnvironment();
    }

    public void initialize() throws Exception {
        try {
            // Download model if needed and load from file path directly
            Log.d(TAG, "Loading face embedding model...");
            ModelDownloader downloader = new ModelDownloader(context);
            File modelFile = downloader.getModelFile("w600k_r50.onnx");
            
            Log.d(TAG, "Model file ready, size: " + modelFile.length() + " bytes");
            
            // Load with optimized multi-threaded CPU configuration
            session = OrtSessionHelper.createSession(env, modelFile.getAbsolutePath(), TAG);
            Log.d(TAG, "Face embedding model initialized successfully");
        } catch (Exception e) {
            Log.e(TAG, "Error loading face embedding model", e);
            throw new Exception("Failed to load face embedding model: " + e.getMessage());
        }
    }

    public float[] getEmbedding(Bitmap faceBitmap) throws OrtException {
        if (session == null) {
            throw new IllegalStateException("Model not initialized");
        }

        Bitmap resizedFace = Bitmap.createScaledBitmap(faceBitmap, INPUT_SIZE, INPUT_SIZE, true);
        OnnxTensor inputTensor = null;
        OrtSession.Result results = null;
        try {
            float[] inputData = bitmapToFloatArray(resizedFace);
            long[] shape = {1, 3, INPUT_SIZE, INPUT_SIZE};
            inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape);

            String inputName = session.getInputNames().iterator().next();
            results = session.run(java.util.Collections.singletonMap(inputName, inputTensor));

            float[][] embedding = (float[][]) results.get(0).getValue();
            if (embedding == null || embedding.length == 0 || embedding[0] == null ||
                    embedding[0].length != 512) {
                throw new OrtException("Unexpected ArcFace embedding output shape");
            }
            return l2Normalize(embedding[0]);
        } finally {
            if (results != null) results.close();
            if (inputTensor != null) inputTensor.close();
            if (resizedFace != faceBitmap && !resizedFace.isRecycled()) resizedFace.recycle();
        }
    }

    /**
     * L2 normalization of the embedding vector
     * This is CRITICAL for proper face similarity comparison
     */
    private float[] l2Normalize(float[] embedding) {
        if (embedding == null || embedding.length != 512) {
            throw new IllegalStateException("ArcFace must return a 512-value embedding");
        }

        // Accumulate in double precision and reject invalid model output rather
        // than passing a zero/NaN identity vector into the INSwapper stage.
        double normSquared = 0.0;
        for (float value : embedding) {
            if (Float.isNaN(value) || Float.isInfinite(value)) {
                throw new IllegalStateException("ArcFace returned a non-finite embedding value");
            }
            normSquared += (double) value * value;
        }
        double norm = Math.sqrt(normSquared);
        if (!(norm > 1.0e-12) || Double.isNaN(norm) || Double.isInfinite(norm)) {
            throw new IllegalStateException("ArcFace returned an empty or invalid face embedding");
        }

        float[] normalized = new float[embedding.length];
        for (int i = 0; i < embedding.length; i++) {
            normalized[i] = (float) (embedding[i] / norm);
        }
        return normalized;
    }

    private float[] bitmapToFloatArray(Bitmap bitmap) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);

        float[] output = new float[3 * width * height];
        
        // Convert to CHW format with normalization
        for (int i = 0; i < pixels.length; i++) {
            int pixel = pixels[i];
            int r = (pixel >> 16) & 0xFF;
            int g = (pixel >> 8) & 0xFF;
            int b = pixel & 0xFF;

            output[i] = (r - 127.5f) / 127.5f;
            output[pixels.length + i] = (g - 127.5f) / 127.5f;
            output[2 * pixels.length + i] = (b - 127.5f) / 127.5f;
        }

        return output;
    }

    public void close() {
        if (session != null) {
            try {
                session.close();
            } catch (OrtException e) {
                Log.e(TAG, "Error closing session", e);
            }
        }
    }
}
