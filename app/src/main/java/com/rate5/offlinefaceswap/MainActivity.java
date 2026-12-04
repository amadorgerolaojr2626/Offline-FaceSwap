package com.rate5.offlinefaceswap;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.google.android.gms.tasks.Tasks;

import java.io.InputStream;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int PICK_FACE = 1001;
    private static final int PICK_VIDEO = 1002;
    private TextView faceStatus;
    private TextView videoStatus;
    private TextView resultStatus;
    private Uri faceUri;
    private Uri videoUri;
    private ExecutorService worker;
    private FaceDetector detector;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        worker = Executors.newSingleThreadExecutor();
        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .build();
        detector = FaceDetection.getClient(options);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(36, 48, 36, 36);
        root.setGravity(Gravity.TOP);
        root.setBackgroundColor(0xFFF5F6FA);

        TextView title = new TextView(this);
        title.setText("Offline FaceSwap");
        title.setTextSize(28);
        title.setTextColor(0xFF151923);
        title.setGravity(Gravity.CENTER);
        title.setPadding(0, 8, 0, 12);
        root.addView(title, match());

        TextView subtitle = new TextView(this);
        subtitle.setText("Choose a face photo and a video. Media stays on your device.");
        subtitle.setTextSize(15);
        subtitle.setTextColor(0xFF555D6D);
        subtitle.setGravity(Gravity.CENTER);
        subtitle.setPadding(0, 0, 0, 32);
        root.addView(subtitle, match());

        Button chooseFace = new Button(this);
        chooseFace.setText("1. Choose face photo");
        root.addView(chooseFace, match());
        chooseFace.setOnClickListener(v -> pick(PICK_FACE, "image/*"));
        faceStatus = status("No face photo selected");
        root.addView(faceStatus, match());

        Button chooseVideo = new Button(this);
        chooseVideo.setText("2. Choose target video");
        root.addView(chooseVideo, match());
        chooseVideo.setOnClickListener(v -> pick(PICK_VIDEO, "video/*"));
        videoStatus = status("No video selected");
        root.addView(videoStatus, match());

        TextView note = new TextView(this);
        note.setText("On-device face detection is connected. This milestone checks the selected photo and the video's first frame. Face swapping and video export are not connected yet.");
        note.setTextSize(13);
        note.setTextColor(0xFF6A5260);
        note.setPadding(4, 28, 4, 20);
        root.addView(note, match());

        Button process = new Button(this);
        process.setText("Check faces");
        root.addView(process, match());
        resultStatus = status("Ready for face detection");
        root.addView(resultStatus, match());
        process.setOnClickListener(v -> checkSelectedMedia());
        setContentView(root);
    }

    private void checkSelectedMedia() {
        if (faceUri == null || videoUri == null) {
            Toast.makeText(this, "Select both a face photo and a video first.", Toast.LENGTH_LONG).show();
            return;
        }
        resultStatus.setText("Checking faces on this device…");
        worker.execute(() -> {
            Bitmap source = null;
            Bitmap frame = null;
            MediaMetadataRetriever retriever = new MediaMetadataRetriever();
            try {
                source = decodeSampledImage(faceUri, 1280);
                retriever.setDataSource(this, videoUri);
                frame = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC);
                if (source == null) throw new IllegalStateException("Could not read the selected photo.");
                if (frame == null) throw new IllegalStateException("Could not read a frame from this video.");

                List<Face> sourceFaces = Tasks.await(detector.process(InputImage.fromBitmap(source, 0)));
                List<Face> targetFaces = Tasks.await(detector.process(InputImage.fromBitmap(frame, 0)));
                final String message;
                if (sourceFaces.isEmpty()) {
                    message = "No face detected in the source photo. Try a clear, front-facing photo.";
                } else if (targetFaces.isEmpty()) {
                    message = "No face detected in the video's first frame. Try a video with a visible face near the beginning.";
                } else {
                    int sourcePoints = countAlignmentLandmarks(sourceFaces.get(0));
                    int targetPoints = countAlignmentLandmarks(targetFaces.get(0));
                    message = "Face analysis successful: " + sourceFaces.size() + " face(s) in the photo ("
                            + sourcePoints + "/5 alignment points on the first face); "
                            + targetFaces.size() + " face(s) in the first video frame ("
                            + targetPoints + "/5 points on the first face). This prepares face alignment; "
                            + "face replacement is not connected yet.";
                }
                runOnUiThread(() -> resultStatus.setText(message));
            } catch (Exception e) {
                String detail = e.getCause() != null && e.getCause().getMessage() != null
                        ? e.getCause().getMessage() : e.getMessage();
                String message = "Face check failed: " + (detail == null ? "unsupported or unreadable media" : detail);
                runOnUiThread(() -> resultStatus.setText(message));
            } finally {
                if (source != null) source.recycle();
                if (frame != null) frame.recycle();
                try {
                    retriever.release();
                } catch (Exception ignored) {
                    // Releasing media metadata resources must not crash cleanup.
                }
            }
        });
    }

    private int countAlignmentLandmarks(Face face) {
        int count = 0;
        int[] required = {
                com.google.mlkit.vision.face.FaceLandmark.LEFT_EYE,
                com.google.mlkit.vision.face.FaceLandmark.RIGHT_EYE,
                com.google.mlkit.vision.face.FaceLandmark.NOSE_BASE,
                com.google.mlkit.vision.face.FaceLandmark.LEFT_MOUTH,
                com.google.mlkit.vision.face.FaceLandmark.RIGHT_MOUTH
        };
        for (int type : required) {
            if (face.getLandmark(type) != null) count++;
        }
        return count;
    }

    private Bitmap decodeSampledImage(Uri uri, int maxDimension) throws Exception {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) return null;
            BitmapFactory.decodeStream(input, null, bounds);
        }
        int sample = 1;
        while (bounds.outWidth / sample > maxDimension || bounds.outHeight / sample > maxDimension) {
            sample *= 2;
        }
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inSampleSize = sample;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            return input == null ? null : BitmapFactory.decodeStream(input, null, options);
        }
    }

    private void pick(int requestCode, String mimeType) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType(mimeType);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, requestCode);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        Uri selected = data.getData();
        try {
            getContentResolver().takePersistableUriPermission(selected, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException ignored) { }
        if (requestCode == PICK_FACE) {
            faceUri = selected;
            faceStatus.setText("Face photo selected");
        } else if (requestCode == PICK_VIDEO) {
            videoUri = selected;
            videoStatus.setText("Target video selected");
        }
    }

    private TextView status(String text) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(14);
        view.setTextColor(0xFF303746);
        view.setPadding(8, 8, 8, 24);
        return view;
    }

    private LinearLayout.LayoutParams match() {
        return new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    @Override
    protected void onDestroy() {
        if (worker != null) worker.shutdownNow();
        if (detector != null) detector.close();
        super.onDestroy();
    }
}