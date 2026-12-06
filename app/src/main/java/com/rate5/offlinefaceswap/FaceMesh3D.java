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
    // MediaPipe's standard face-oval loop, ordered around the full face boundary.
    private static final int[] OVAL_INDEX = {10,338,297,332,284,251,389,356,454,323,361,288,
        397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,
        54,103,67,109};
    // ArcFace/GHOST expects eye centers, nose tip and mouth corners (not eye outer corners).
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

        // MediaPipe indices: eye outer/inner corners are averaged to match the
        // eye-center convention used by the existing five-point GHOST template.
        NormalizedLandmark leftOuter = points.get(33), leftInner = points.get(133);
        NormalizedLandmark rightInner = points.get(362), rightOuter = points.get(263);
        NormalizedLandmark leftEye = midpoint(leftOuter, leftInner);
        NormalizedLandmark rightEye = midpoint(rightOuter, rightInner);
        NormalizedLandmark nose = points.get(1);
        NormalizedLandmark mouthLeft = points.get(61), mouthRight = points.get(291);
        float[][] anchors = {
            {leftEye.x() * bitmap.getWidth(), leftEye.y() * bitmap.getHeight()},
            {rightEye.x() * bitmap.getWidth(), rightEye.y() * bitmap.getHeight()},
            {nose.x() * bitmap.getWidth(), nose.y() * bitmap.getHeight()},
            {mouthLeft.x() * bitmap.getWidth(), mouthLeft.y() * bitmap.getHeight()},
            {mouthRight.x() * bitmap.getWidth(), mouthRight.y() * bitmap.getHeight()}
        };
        for (float[] anchor : anchors) {
            if (!Float.isFinite(anchor[0]) || !Float.isFinite(anchor[1])) return null;
        }
        float[][] faceOval = new float[OVAL_INDEX.length][2];
        for (int i = 0; i < OVAL_INDEX.length; i++) {
            NormalizedLandmark point = points.get(OVAL_INDEX[i]);
            faceOval[i][0] = point.x() * bitmap.getWidth();
            faceOval[i][1] = point.y() * bitmap.getHeight();
            if (!Float.isFinite(faceOval[i][0]) || !Float.isFinite(faceOval[i][1])) return null;
        }

        // Estimate orientation from the 3D eye line and nose displacement.
        float eyeDx = rightEye.x() - leftEye.x();
        float eyeDy = rightEye.y() - leftEye.y();
        float roll = (float) Math.toDegrees(Math.atan2(eyeDy, eyeDx));
        float eyeMidX = (leftEye.x() + rightEye.x()) * 0.5f;
        float eyeMidY = (leftEye.y() + rightEye.y()) * 0.5f;
        float eyeMidZ = (leftEye.z() + rightEye.z()) * 0.5f;
        float eyeWidth = Math.max(0.0001f, (float) Math.sqrt(eyeDx * eyeDx + eyeDy * eyeDy));
        float yaw = (float) Math.toDegrees(Math.atan2(nose.z() - eyeMidZ, eyeWidth));
        float pitch = (float) Math.toDegrees(Math.atan2(nose.y() - eyeMidY, eyeWidth));
        return new MeshResult(anchors, faceOval, roll, yaw, pitch, points.size());
    }

    private static NormalizedLandmark midpoint(NormalizedLandmark a, NormalizedLandmark b) {
        return NormalizedLandmark.create((a.x() + b.x()) * 0.5f,
                (a.y() + b.y()) * 0.5f, (a.z() + b.z()) * 0.5f);
    }

    @Override public void close() { landmarker.close(); }

    public static final class MeshResult {
        public final float[][] anchors5;
        public final float[][] faceOval;
        public final float rollDegrees, yawEstimateDegrees, pitchEstimateDegrees;
        public final int landmarkCount;
        MeshResult(float[][] anchors5, float[][] faceOval, float roll, float yaw, float pitch, int count) {
            this.anchors5 = anchors5; this.faceOval = faceOval; this.rollDegrees = roll;
            this.yawEstimateDegrees = yaw; this.pitchEstimateDegrees = pitch;
            this.landmarkCount = count;
        }
    }
}
