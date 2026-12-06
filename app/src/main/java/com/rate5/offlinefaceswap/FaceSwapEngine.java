package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.io.IOException;

public final class FaceSwapEngine implements AutoCloseable {
    private static final String YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4";
    private static final String ARCFACE_SHA256 = "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1";
    private static final String GHOST_CONVERTER_SHA256 = "9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957";
    private static final String GHOST_SWAPPER_SHA256 = "4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924";
    private static final String LANDMARK68_SHA256 = "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285";
    private static final String FACE_MESH_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff";

    private final Context context;
    private final OrtSession detectorSession, identitySession, converterSession, swapperSession, landmark68Session;
    private final FaceMesh3D faceMesh3D;
    private final SourceIdentityPipeline sourcePipeline;
    private final TargetFrameProcessor targetPipeline;
    private boolean closed;

    private FaceSwapEngine(Context context, OrtSession detector, OrtSession identity,
            OrtSession converter, OrtSession swapper, OrtSession landmark68, FaceMesh3D faceMesh3D)
            throws IOException, OrtException {
        this.context = context.getApplicationContext();
        OrtEnvironment environment = OrtEnvironment.getEnvironment();
        detectorSession = detector; identitySession = identity; converterSession = converter;
        swapperSession = swapper; landmark68Session = landmark68; this.faceMesh3D = faceMesh3D;
        sourcePipeline = new SourceIdentityPipeline(environment, detector, identity, converter);
        targetPipeline = new TargetFrameProcessor(environment, detector, swapper, landmark68, faceMesh3D);
    }

    public static FaceSwapEngine open(Context context) throws IOException, OrtException {
        if (context == null) throw new IllegalArgumentException("Context is required.");
        File directory = OfflineModelRuntime.getModelDirectory(context.getFilesDir());
        File detector = new File(directory, "face_detection_yunet_2023mar.onnx");
        File identity = new File(directory, "arcface_w600k_r50.onnx");
        File converter = new File(directory, "crossface_ghost.onnx");
        File swapper = new File(directory, "ghost_1_256.onnx");
        File landmark68 = new File(directory, "2dfan4.onnx");
        File meshModel = new File(directory, "face_landmarker.task");

        OrtSession detectorSession = null, identitySession = null, converterSession = null;
        OrtSession swapperSession = null, landmark68Session = null;
        FaceMesh3D faceMesh = null;
        try {
            detectorSession = OfflineModelRuntime.openVerifiedCpuSession(detector, YUNET_SHA256);
            identitySession = OfflineModelRuntime.openVerifiedCpuSession(identity, ARCFACE_SHA256);
            converterSession = OfflineModelRuntime.openVerifiedCpuSession(converter, GHOST_CONVERTER_SHA256);
            swapperSession = OfflineModelRuntime.openVerifiedCpuSession(swapper, GHOST_SWAPPER_SHA256);
            landmark68Session = OfflineModelRuntime.openVerifiedCpuSession(landmark68, LANDMARK68_SHA256);
            ModelFileVerifier.verifySha256(meshModel, FACE_MESH_SHA256);
            faceMesh = FaceMesh3D.open(context, meshModel);
            return new FaceSwapEngine(context, detectorSession, identitySession, converterSession,
                    swapperSession, landmark68Session, faceMesh);
        } catch (IOException | OrtException | RuntimeException error) {
            if (faceMesh != null) faceMesh.close();
            closeQuietly(landmark68Session); closeQuietly(swapperSession);
            closeQuietly(converterSession); closeQuietly(identitySession); closeQuietly(detectorSession);
            if (error instanceof IOException) throw (IOException) error;
            if (error instanceof OrtException) throw (OrtException) error;
            throw new IOException("Could not initialize the face-swap models: " + error.getMessage(), error);
        }
    }

    public float[] prepareSource(Bitmap sourcePhoto) throws IOException, OrtException {
        ensureOpen(); return sourcePipeline.prepare(sourcePhoto);
    }

    public Bitmap swapImage(Bitmap targetImage, float[] sourceIdentity) throws IOException, OrtException {
        ensureOpen();
        if (targetImage == null || targetImage.isRecycled()) throw new IOException("The target image is unavailable.");
        if (sourceIdentity == null || sourceIdentity.length == 0) throw new IOException("The source identity has not been prepared.");
        return targetPipeline.processFrame(targetImage, sourceIdentity);
    }

    public VideoExportPipeline.ExportResult exportVideo(Uri targetVideo, float[] sourceIdentity,
            File outputFile, VideoExportPipeline.ProgressListener progress) throws IOException, OrtException {
        ensureOpen();
        return new VideoExportPipeline(context, targetPipeline).export(targetVideo, sourceIdentity, outputFile, progress);
    }

    private void ensureOpen() throws IOException {
        if (closed) throw new IOException("The face-swap engine is closed.");
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        faceMesh3D.close();
        closeQuietly(landmark68Session); closeQuietly(swapperSession);
        closeQuietly(converterSession); closeQuietly(identitySession); closeQuietly(detectorSession);
    }

    private static void closeQuietly(OrtSession session) {
        if (session != null) try { session.close(); } catch (OrtException ignored) { }
    }
}
