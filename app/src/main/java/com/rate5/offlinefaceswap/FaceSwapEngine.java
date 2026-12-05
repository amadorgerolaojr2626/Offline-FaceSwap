package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.io.IOException;

/**
 * Owns the local ONNX sessions and exposes the real source-photo and video
 * processing pipeline. All inference and media processing stay on-device.
 */
public final class FaceSwapEngine implements AutoCloseable {
    private static final String YUNET_SHA256 =
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4";
    private static final String ARCFACE_SHA256 =
            "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1";
    private static final String GHOST_CONVERTER_SHA256 =
            "9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957";
    private static final String GHOST_SWAPPER_SHA256 =
            "4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924";

    private static final String LANDMARK68_SHA256 =\n            "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285";\n\n    private final Context context;
    private final OrtSession detectorSession;
    private final OrtSession identitySession;
    private final OrtSession converterSession;
    private final OrtSession swapperSession;\n    private final OrtSession landmark68Session;
    private final SourceIdentityPipeline sourcePipeline;
    private final TargetFrameProcessor targetPipeline;
    private boolean closed;

    private FaceSwapEngine(Context context, OrtSession detector, OrtSession identity,
                           OrtSession converter, OrtSession swapper, OrtSession landmark68) throws IOException, OrtException {
        this.context = context.getApplicationContext();
        OrtEnvironment environment = OrtEnvironment.getEnvironment();
        detectorSession = detector;
        identitySession = identity;
        converterSession = converter;
        swapperSession = swapper;\n        landmark68Session = landmark68;
        sourcePipeline = new SourceIdentityPipeline(environment, detector, identity, converter);
        targetPipeline = new TargetFrameProcessor(environment, detector, swapper, landmark68);
    }

    /** Opens only hash-verified model files from the app-private model directory. */
    public static FaceSwapEngine open(Context context) throws IOException, OrtException {
        if (context == null) throw new IllegalArgumentException("Context is required.");
        File directory = OfflineModelRuntime.getModelDirectory(context.getFilesDir());
        File detector = new File(directory, "face_detection_yunet_2023mar.onnx");
        File identity = new File(directory, "arcface_w600k_r50.onnx");
        File converter = new File(directory, "crossface_ghost.onnx");
        File swapper = new File(directory, "ghost_1_256.onnx");\n        File landmark68 = new File(directory, "2dfan4.onnx");

        OrtSession detectorSession = null;
        OrtSession identitySession = null;
        OrtSession converterSession = null;
        OrtSession swapperSession = null;\n        OrtSession landmark68Session = null;
        try {
            detectorSession = OfflineModelRuntime.openVerifiedCpuSession(detector, YUNET_SHA256);
            identitySession = OfflineModelRuntime.openVerifiedCpuSession(identity, ARCFACE_SHA256);
            converterSession = OfflineModelRuntime.openVerifiedCpuSession(converter, GHOST_CONVERTER_SHA256);
            swapperSession = OfflineModelRuntime.openVerifiedCpuSession(swapper, GHOST_SWAPPER_SHA256);\n            landmark68Session = OfflineModelRuntime.openVerifiedCpuSession(landmark68, LANDMARK68_SHA256);
            return new FaceSwapEngine(context, detectorSession, identitySession, converterSession, swapperSession, landmark68Session);
        } catch (IOException | OrtException error) {
            closeQuietly(landmark68Session);\n            closeQuietly(landmark68Session);\n        closeQuietly(swapperSession);
            closeQuietly(converterSession);
            closeQuietly(identitySession);
            closeQuietly(detectorSession);
            throw error;
        }
    }

    /** Extracts the source identity from a single-person photo. */
    public float[] prepareSource(Bitmap sourcePhoto) throws IOException, OrtException {
        ensureOpen();
        return sourcePipeline.prepare(sourcePhoto);
    }

    /** Swaps the selected source identity into the selected video and writes an MP4. */
    public VideoExportPipeline.ExportResult exportVideo(Uri targetVideo, float[] sourceIdentity,
                                                         File outputFile,
                                                         VideoExportPipeline.ProgressListener progress)
            throws IOException, OrtException {
        ensureOpen();
        VideoExportPipeline pipeline = new VideoExportPipeline(context, targetPipeline);
        return pipeline.export(targetVideo, sourceIdentity, outputFile, progress);
    }

    private void ensureOpen() throws IOException {
        if (closed) throw new IOException("The face-swap engine is closed.");
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        closeQuietly(swapperSession);
        closeQuietly(converterSession);
        closeQuietly(identitySession);
        closeQuietly(detectorSession);
    }

    private static void closeQuietly(OrtSession session) {
        if (session != null) {
            try { session.close(); } catch (OrtException ignored) { }
        }
    }
}
