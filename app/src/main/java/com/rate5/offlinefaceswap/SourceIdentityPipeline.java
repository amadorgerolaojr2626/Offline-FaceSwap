package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;

import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtEnvironment;

import java.io.IOException;
import java.util.List;

/**
 * Source identity preparation matching FaceFusion's GHOST pipeline:
 * YuNet -> ArcFace 112 v2 alignment -> ArcFace w600k_r50 -> crossface_ghost.
 */
public final class SourceIdentityPipeline {
    private final YuNetFaceDetector detector;
    private final ArcFaceEmbedder embedder;
    private final GhostEmbeddingConverter converter;

    public SourceIdentityPipeline(OrtEnvironment environment, OrtSession detectorSession,
                                   OrtSession identitySession, OrtSession converterSession) {
        detector = new YuNetFaceDetector(environment, detectorSession);
        embedder = new ArcFaceEmbedder(environment, identitySession);
        converter = new GhostEmbeddingConverter(environment, converterSession);
    }

    /** Returns one normalized 512D identity vector expected by GHOST. */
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
