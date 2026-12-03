package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Rect;

import com.google.android.gms.tasks.Task;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetectorOptions;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Local face detection for user-selected images and decoded video frames.
 * Uses the bundled ML Kit model; it does not send image pixels to a server.
 */
public final class LocalFaceDetector implements AutoCloseable {
    public static final class Detection {
        public final Rect bounds;
        public final float yaw;
        public final float roll;

        private Detection(Face face) {
            bounds = new Rect(face.getBoundingBox());
            yaw = face.getHeadEulerAngleY();
            roll = face.getHeadEulerAngleZ();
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

    /** Detects faces in a bitmap already loaded on this device. */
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
            for (Face face : task.getResult()) {
                detections.add(new Detection(face));
            }
            return Collections.unmodifiableList(detections);
        });
    }

    @Override
    public void close() {
        detector.close();
    }
}
