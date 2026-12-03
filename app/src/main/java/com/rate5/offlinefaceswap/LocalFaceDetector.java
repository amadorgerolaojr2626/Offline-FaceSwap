package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.PointF;
import android.graphics.Rect;

import com.google.android.gms.tasks.Task;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.google.mlkit.vision.face.FaceLandmark;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Local face detection and five-point landmark extraction.
 * Images are processed on-device by the bundled ML Kit model.
 */
public final class LocalFaceDetector implements AutoCloseable {
    public static final class Detection {
        public final Rect bounds;
        public final float yaw;
        public final float roll;
        /** Landmark order: left eye, right eye, nose base, mouth left, mouth right. */
        public final float[] fivePointLandmarks;

        private Detection(Face face) {
            bounds = new Rect(face.getBoundingBox());
            yaw = face.getHeadEulerAngleY();
            roll = face.getHeadEulerAngleZ();
            float[] points = new float[10];
            int[] types = {
                    FaceLandmark.LEFT_EYE, FaceLandmark.RIGHT_EYE, FaceLandmark.NOSE_BASE,
                    FaceLandmark.MOUTH_LEFT, FaceLandmark.MOUTH_RIGHT
            };
            for (int i = 0; i < types.length; i++) {
                FaceLandmark landmark = face.getLandmark(types[i]);
                if (landmark == null) {
                    points = null;
                    break;
                }
                PointF p = landmark.getPosition();
                points[i * 2] = p.x;
                points[i * 2 + 1] = p.y;
            }
            fivePointLandmarks = points;
        }
    }

    private final com.google.mlkit.vision.face.FaceDetector detector;

    public LocalFaceDetector() {
        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .enableTracking()
                .build();
        detector = FaceDetection.getClient(options);
    }

    public Task<List<Detection>> detect(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) {
            throw new IllegalArgumentException("A valid bitmap is required.");
        }
        InputImage image = InputImage.fromBitmap(bitmap, 0);
        return detector.process(image).continueWith(task -> {
            if (!task.isSuccessful()) {
                Exception cause = task.getException();
                if (cause != null) throw cause;
                throw new IllegalStateException("Face detection failed.");
            }
            List<Detection> detections = new ArrayList<>();
            for (Face face : task.getResult()) detections.add(new Detection(face));
            return Collections.unmodifiableList(detections);
        });
    }

    @Override
    public void close() {
        detector.close();
    }
}
