package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;

import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.io.FileInputStream;
import java.util.List;

/**
 * Google MediaPipe 478-point 3D face mesh.
 * Produces projected five-point anchors for the existing GHOST input contract,
 * plus estimated head pose angles for diagnostics and future mesh warping.
 */
public final class FaceMesh3D implements AutoCloseable {
    private static final int[] ANCHOR_INDEX = {33, 263, 1, 61, 291};
    private final FaceLandmarker landmarker;

    public static FaceMesh3D open(Context context, File modelFile) throws IOException {
        if (context == null || modelFile == null || !modelFile.isFile()) {
            throw new IOException("The 3D face mesh model is missing.");
        }
        try (FileInputStream input = new FileInputStream(modelFile);
             FileChannel channel = input.getChannel()) {
            ByteBuffer model = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size());
            BaseOptions base = BaseOptions.builder().setModelAssetBuffer(model).build();
            FaceLandmarker.FaceLandmarkerOptions options =
                FaceLandmarker.FaceLandmarkerOptions.builder()
                    .setBaseOptions(base)
                    .setRunningMode(RunningMode.IMAGE)
                    .setNumFaces(1)
                    .setOutputFaceBlendshapes(false)
                    .setOutputFacialTransformationMatrixes(true)
                    .build();
            return new FaceMesh3D(FaceLandmarker.createFromOptions(context, options));
        } catch (RuntimeException error) {
            throw new IOException("Could not initialize the 3D face mesh: " + error.getMessage(), error);
        }
    }

    private FaceMesh3D(FaceLandmarker landmarker) { this.landmarker = landmarker; }

    public MeshResult detect(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) return null;
        MPImage image = new BitmapImageBuilder(bitmap).build();
        FaceLandmarkerResult result = landmarker.detect(image);
        if (result.faceLandmarks().isEmpty()) return null;
        List<NormalizedLandmark> points = result.faceLandmarks().get(0);
        if (points.size() < 478) return null;

        float[][] anchors = new float[5][2];
        for (int i = 0; i < ANCHOR_INDEX.length; i++) {
            NormalizedLandmark point = points.get(ANCHOR_INDEX[i]);
            anchors[i][0] = point.x() * bitmap.getWidth();
            anchors[i][1] = point.y() * bitmap.getHeight();
            if (!Float.isFinite(anchors[i][0]) || !Float.isFinite(anchors[i][1])) return null;
        }

        // Estimate orientation from the 3D eye line and nose displacement.
        NormalizedLandmark leftEye = points.get(33), rightEye = points.get(263), nose = points.get(1);
        float eyeDx = rightEye.x() - leftEye.x();
        float eyeDy = rightEye.y() - leftEye.y();
        float roll = (float) Math.toDegrees(Math.atan2(eyeDy, eyeDx));
        float eyeMidX = (leftEye.x() + rightEye.x()) * 0.5f;
        float eyeMidY = (leftEye.y() + rightEye.y()) * 0.5f;
        float eyeMidZ = (leftEye.z() + rightEye.z()) * 0.5f;
        float eyeWidth = Math.max(0.0001f, (float) Math.sqrt(eyeDx * eyeDx + eyeDy * eyeDy));
        float yaw = (float) Math.toDegrees(Math.atan2(nose.z() - eyeMidZ, eyeWidth));
        float pitch = (float) Math.toDegrees(Math.atan2(nose.y() - eyeMidY, eyeWidth));
        return new MeshResult(anchors, roll, yaw, pitch, points.size());
    }

    @Override public void close() { landmarker.close(); }

    public static final class MeshResult {
        public final float[][] anchors5;
        public final float rollDegrees, yawEstimateDegrees, pitchEstimateDegrees;
        public final int landmarkCount;
        MeshResult(float[][] anchors5, float roll, float yaw, float pitch, int count) {
            this.anchors5 = anchors5; this.rollDegrees = roll;
            this.yawEstimateDegrees = yaw; this.pitchEstimateDegrees = pitch;
            this.landmarkCount = count;
        }
    }
}
