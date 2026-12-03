package com.rate5.offlinefaceswap;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.InputStream;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int PICK_FACE = 1001;
    private static final int PICK_VIDEO = 1002;
    private static final int PICK_SWAP_MODEL = 1003;
    private static final int PICK_ARCFACE_MODEL = 1004;
    private static final int PICK_EMAP = 1005;
    private TextView faceStatus;
    private TextView videoStatus;
    private TextView progressStatus;
    private TextView modelStatus;
    private Button processButton;
    private Uri faceUri;
    private Uri videoUri;
    private final ExecutorService ioExecutor = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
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
        subtitle.setText("Choose a source face and a target video. Media is processed on this device.");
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

        Button chooseSwapModel = new Button(this);
        chooseSwapModel.setText("3. Import face-swap ONNX model");
        root.addView(chooseSwapModel, match());
        chooseSwapModel.setOnClickListener(v -> pick(PICK_SWAP_MODEL, "*/*"));

        Button chooseArcFace = new Button(this);
        chooseArcFace.setText("4. Import ArcFace ONNX model");
        root.addView(chooseArcFace, match());
        chooseArcFace.setOnClickListener(v -> pick(PICK_ARCFACE_MODEL, "*/*"));

        Button chooseEmap = new Button(this);
        chooseEmap.setText("5. Import matching EMAP matrix");
        root.addView(chooseEmap, match());
        chooseEmap.setOnClickListener(v -> pick(PICK_EMAP, "*/*"));

        modelStatus = status(getModelStatus());
        root.addView(modelStatus, match());

        Button validateModels = new Button(this);
        validateModels.setText("6. Check imported model compatibility");
        root.addView(validateModels, match());
        validateModels.setOnClickListener(v -> validateLocalModels());

        TextView note = new TextView(this);
        note.setText("Models are imported from files you choose and stored in private app storage. No model is downloaded automatically. Face replacement and video export are still being built.");
        note.setTextSize(13);
        note.setTextColor(0xFF6A5260);
        note.setPadding(4, 28, 4, 20);
        root.addView(note, match());

        progressStatus = status("Ready");
        root.addView(progressStatus, match());

        processButton = new Button(this);
        processButton.setText("Test local face detection");
        root.addView(processButton, match());
        processButton.setOnClickListener(v -> startLocalDetection());
        setContentView(root);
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
        } else {
            ModelFileStore.Kind kind;
            if (requestCode == PICK_SWAP_MODEL) kind = ModelFileStore.Kind.SWAP_MODEL;
            else if (requestCode == PICK_ARCFACE_MODEL) kind = ModelFileStore.Kind.ARCFACE_MODEL;
            else if (requestCode == PICK_EMAP) kind = ModelFileStore.Kind.EMAP_MATRIX;
            else return;
            progressStatus.setText("Importing model into private app storage…");
            ioExecutor.execute(() -> {
                try {
                    ModelFileStore.importFile(this, selected, kind);
                    runOnUiThread(() -> {
                        modelStatus.setText(getModelStatus());
                        progressStatus.setText("Model file imported locally");
                    });
                } catch (Exception error) {
                    runOnUiThread(() -> finishWithError(error));
                }
            });
        }
    }

    private void validateLocalModels() {
        if (!ModelFileStore.isImported(this, ModelFileStore.Kind.SWAP_MODEL)
                || !ModelFileStore.isImported(this, ModelFileStore.Kind.ARCFACE_MODEL)
                || !ModelFileStore.isImported(this, ModelFileStore.Kind.EMAP_MATRIX)) {
            Toast.makeText(this, "Import all three model files first.", Toast.LENGTH_LONG).show();
            return;
        }
        progressStatus.setText("Checking ONNX model inputs locally…");
        ioExecutor.execute(() -> {
            try (ArcFaceIdentityModel arcFace = new ArcFaceIdentityModel(
                         ModelFileStore.getFile(this, ModelFileStore.Kind.ARCFACE_MODEL));
                 OnnxFaceSwapModel swap = new OnnxFaceSwapModel(
                         ModelFileStore.getFile(this, ModelFileStore.Kind.SWAP_MODEL))) {
                File emap = ModelFileStore.getFile(this, ModelFileStore.Kind.EMAP_MATRIX);
                if (emap.length() != 512L * 512L * 4L) {
                    throw new IllegalStateException("EMAP file must contain 512 x 512 float32 values.");
                }
                runOnUiThread(() -> progressStatus.setText(
                        "Model files loaded; tensor shapes accepted. Full frame replacement is not connected yet."));
            } catch (Exception error) {
                runOnUiThread(() -> finishWithError(error));
            }
        });
    }

    private String getModelStatus() {
        return "Local models: swap " + (ModelFileStore.isImported(this, ModelFileStore.Kind.SWAP_MODEL) ? "ready" : "missing")
                + " | ArcFace " + (ModelFileStore.isImported(this, ModelFileStore.Kind.ARCFACE_MODEL) ? "ready" : "missing")
                + " | EMAP " + (ModelFileStore.isImported(this, ModelFileStore.Kind.EMAP_MATRIX) ? "ready" : "missing");
    }

    private void startLocalDetection() {
        if (faceUri == null || videoUri == null) {
            Toast.makeText(this, "Select both a face photo and a video first.", Toast.LENGTH_LONG).show();
            return;
        }
        processButton.setEnabled(false);
        progressStatus.setText("Loading media on this device…");
        final Uri selectedFace = faceUri;
        final Uri selectedVideo = videoUri;
        ioExecutor.execute(() -> {
            Bitmap faceBitmap = null;
            Bitmap videoFrame = null;
            MediaMetadataRetriever retriever = new MediaMetadataRetriever();
            try {
                try (InputStream input = getContentResolver().openInputStream(selectedFace)) {
                    if (input == null) throw new IllegalStateException("Cannot open the selected face photo.");
                    faceBitmap = android.graphics.BitmapFactory.decodeStream(input);
                }
                if (faceBitmap == null) throw new IllegalStateException("The selected photo could not be decoded.");
                retriever.setDataSource(this, selectedVideo);
                videoFrame = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC);
                if (videoFrame == null) throw new IllegalStateException("Could not read the video's first frame.");
                final Bitmap sourceBitmap = faceBitmap;
                final Bitmap targetFrame = videoFrame;
                runOnUiThread(() -> detectBoth(sourceBitmap, targetFrame));
            } catch (Exception error) {
                if (faceBitmap != null && !faceBitmap.isRecycled()) faceBitmap.recycle();
                if (videoFrame != null && !videoFrame.isRecycled()) videoFrame.recycle();
                runOnUiThread(() -> finishWithError(error));
            } finally {
                try { retriever.release(); } catch (Exception ignored) { }
            }
        });
    }

    private void detectBoth(Bitmap sourceBitmap, Bitmap targetFrame) {
        LocalFaceDetector detector = new LocalFaceDetector();
        progressStatus.setText("Detecting faces locally…");
        detector.detect(sourceBitmap)
                .addOnSuccessListener(this, sourceFaces ->
                        detector.detect(targetFrame)
                                .addOnSuccessListener(this, targetFaces -> {
                                    detector.close();
                                    try {
                                        if (sourceFaces.isEmpty() || targetFaces.isEmpty()) {
                                            progressStatus.setText("No face found in one of the selected inputs");
                                            Toast.makeText(this, "A face must be visible in both the photo and the video's first frame.",
                                                    Toast.LENGTH_LONG).show();
                                        } else {
                                            if (sourceFaces.get(0).fivePointLandmarks == null
                                                    || targetFaces.get(0).fivePointLandmarks == null) {
                                                throw new IllegalStateException("Could not find all five face landmarks. Try clearer, front-facing images.");
                                            }
                                            Bitmap sourceAligned112 = FaceTensorPreprocessor.alignArcFace112(
                                                    sourceBitmap, sourceFaces.get(0).fivePointLandmarks);
                                            float[] sourceArcFaceInput = FaceTensorPreprocessor.toArcFaceNhwc(sourceAligned112);
                                            sourceAligned112.recycle();

                                            Bitmap sourceAligned128 = FaceTensorPreprocessor.alignSwap128(
                                                    sourceBitmap, sourceFaces.get(0).fivePointLandmarks);
                                            Bitmap targetAligned128 = FaceTensorPreprocessor.alignSwap128(
                                                    targetFrame, targetFaces.get(0).fivePointLandmarks);
                                            float[] sourceFaceTensor = FaceTensorPreprocessor.toRgbNchw(sourceAligned128);
                                            float[] targetFaceTensor = FaceTensorPreprocessor.toRgbNchw(targetAligned128);
                                            sourceAligned128.recycle();
                                            targetAligned128.recycle();
                                            progressStatus.setText("Five-point alignment complete; 112px identity and 128px swap inputs prepared. Model weights still required.");
                                            Toast.makeText(this,
                                                    "Detected " + sourceFaces.size() + " source face(s) and "
                                                            + targetFaces.size() + " target face(s). Aligned the source face and prepared local model inputs. "
                                                            + "The compatible identity model and its mapping data are still required before swapping.",
                                                    Toast.LENGTH_LONG).show();
                                        }
                                    } catch (Exception preparationError) {
                                        finishWithError(preparationError);
                                    } finally {
                                        sourceBitmap.recycle();
                                        targetFrame.recycle();
                                        processButton.setEnabled(true);
                                    }
                                })
                                .addOnFailureListener(this, error -> {
                                    detector.close();
                                    sourceBitmap.recycle();
                                    targetFrame.recycle();
                                    finishWithError(error);
                                }))
                .addOnFailureListener(this, error -> {
                    detector.close();
                    sourceBitmap.recycle();
                    targetFrame.recycle();
                    finishWithError(error);
                });
    }

    private void finishWithError(Exception error) {
        processButton.setEnabled(true);
        progressStatus.setText("Detection failed");
        Toast.makeText(this, error.getMessage() == null ? "Could not analyze the selected media." : error.getMessage(),
                Toast.LENGTH_LONG).show();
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
        ioExecutor.shutdownNow();
        super.onDestroy();
    }
}
