package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtEnvironment;

import java.io.IOException;
import java.util.List;

/**
 * Experimental still-image identity preparation pipeline:
 * YuNet -> five-point alignment -> AuraFace raw embedding -> GHOST converter.
 *
 * Requires one clearly visible face in the source photo. The returned vector
 * is the normalized converted identity embedding expected by GHOST. This
 * pipeline does not prove the embedding domain is compatible with GHOST.
 */
public final class SourceIdentityPipeline {
    private final YuNetFaceDetector detector;
    private final AuraFaceEmbedder embedder;
    private final GhostEmbeddingConverter converter;

    public SourceIdentityPipeline(OrtEnvironment environment, OrtSession detectorSession,
                                   OrtSession identitySession, OrtSession converterSession) {
        detector = new YuNetFaceDetector(environment, detectorSession);
        embedder = new AuraFaceEmbedder(environment, identitySession);
        converter = new GhostEmbeddingConverter(environment, converterSession);
    }

    /** Returns one converted 512D source identity vector. */
    public float[] prepare(Bitmap sourcePhoto) throws OrtException, IOException {
        List<YuNetFaceDetector.Face> faces = detector.detect(sourcePhoto);
        if (faces.isEmpty()) {
            throw new IOException("No face was detected. Choose a clear, front-facing photo.");
        }
        if (faces.size() != 1) {
            throw new IOException("More than one face was detected. Use a photo with only the intended person.");
        }

        YuNetFaceDetector.Face face = faces.get(0);
        Bitmap aligned = FaceAligner.align(sourcePhoto, face.landmarks, FaceAligner.OUTPUT_SIZE);
        try {
            float[] rawEmbedding = embedder.extractRawEmbedding(aligned);
            return converter.convertAndNormalize(rawEmbedding);
        } finally {
            if (!aligned.isRecycled()) aligned.recycle();
        }
    }
}
