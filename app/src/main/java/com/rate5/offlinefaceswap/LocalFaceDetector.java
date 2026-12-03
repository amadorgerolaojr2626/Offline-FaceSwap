package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.PointF;
import android.graphics.Rect;

import com.google.android.gms.tasks.Task;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceContour;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.google.mlkit.vision.face.FaceLandmark;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Local face detection, identity tracking, and dense contour extraction. */
public final class LocalFaceDetector implements AutoCloseable {
    public static final class Detection {
        public final Rect bounds;
        public final float yaw;
        public final float roll;
        public final int trackingId;
        /** Landmark order: viewer-left eye, viewer-right eye, nose base, viewer-left mouth, viewer-right mouth. */
        public final float[] fivePointLandmarks;
        /** Flattened x,y coordinates of ML Kit's face-oval contour in source-frame pixels. */
        public final float[] faceContour;

        private Detection(Face face) {
            bounds = new Rect(face.getBoundingBox());
            yaw = face.getHeadEulerAngleY();
            roll = face.getHeadEulerAngleZ();
            Integer id = face.getTrackingId();
            trackingId = id == null ? -1 : id;
            float[] points = new float[10];
            // ArcFace template points are ordered viewer-left to viewer-right.
            // ML Kit LEFT/RIGHT are from the subject's perspective, so reverse
            // the eye and mouth corners for a front-facing image.
            int[] types = {
                    FaceLandmark.RIGHT_EYE, FaceLandmark.LEFT_EYE, FaceLandmark.NOSE_BASE,
                    FaceLandmark.MOUTH_RIGHT, FaceLandmark.MOUTH_LEFT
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

            List<PointF> contour = face.getContour(FaceContour.FACE) == null
                    ? null : face.getContour(FaceContour.FACE).getPoints();
            if (contour == null || contour.size() < 8) {
                faceContour = null;
            } else {
                faceContour = new float[contour.size() * 2];
                for (int i = 0; i < contour.size(); i++) {
                    faceContour[i * 2] = contour.get(i).x;
                    faceContour[i * 2 + 1] = contour.get(i).y;
                }
            }
        }
    }

    private final com.google.mlkit.vision.face.FaceDetector detector;

    public LocalFaceDetector() {
        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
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
