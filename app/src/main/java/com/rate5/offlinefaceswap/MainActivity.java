package com.rate5.offlinefaceswap;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Bundle;
import android.os.Build;
import android.content.pm.PackageManager;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;
import android.widget.VideoView;
import android.widget.MediaController;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.List;
import com.google.android.gms.tasks.Tasks;

public class MainActivity extends Activity {
    private static final int PICK_FACE = 1001;
    private static final int PICK_VIDEO = 1002;
    private static final int PICK_SWAP_MODEL = 1003;
    private static final int PICK_ARCFACE_MODEL = 1004;
    private static final int PICK_EMAP = 1005;

    private TextView faceStatus, videoStatus, progressStatus, modelStatus;
    private Button processButton;
    private ProgressBar exportProgress;
    private final Handler progressHandler = new Handler(Looper.getMainLooper());
    private final Runnable progressPoll = new Runnable() {
        @Override public void run() {
            android.content.SharedPreferences prefs = getSharedPreferences("processing_status", MODE_PRIVATE);
            String state = prefs.getString("state", "idle");
            String message = prefs.getString("message", "Ready");
            int percent = prefs.getInt("percent", 0);
            if (progressStatus != null) progressStatus.setText(message + ("running".equals(state) ? " (" + percent + "%)" : ""));
            if (exportProgress != null) {
                exportProgress.setVisibility("idle".equals(state) ? android.view.View.GONE : android.view.View.VISIBLE);
                exportProgress.setProgress(percent);
            }
            if (processButton != null && !"running".equals(state)) processButton.setEnabled(true);
            progressHandler.postDelayed(this, 700);
        }
    };
    private Uri faceUri, videoUri;
    private float[] selectedFaceBox;
    private long selectedFaceTimeUs;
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
        subtitle.setText("Select a face photo and target video. Face replacement and MP4 export run on this device.");
        subtitle.setTextSize(15);
        subtitle.setTextColor(0xFF555D6D);
        subtitle.setGravity(Gravity.CENTER);
        subtitle.setPadding(0, 0, 0, 28);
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
        chooseEmap.setText("5. Import matching EMAP .npy or raw matrix");
        root.addView(chooseEmap, match());
        chooseEmap.setOnClickListener(v -> pick(PICK_EMAP, "*/*"));

        modelStatus = status(getModelStatus());
        root.addView(modelStatus, match());

        Button validateModels = new Button(this);
        validateModels.setText("6. Check imported model compatibility");
        root.addView(validateModels, match());
        validateModels.setOnClickListener(v -> validateLocalModels());

        TextView note = new TextView(this);
        note.setText("All media and AI processing stay on this device. Import compatible model files before exporting. Long videos may take time and use substantial memory.");
        note.setTextSize(13);
        note.setTextColor(0xFF6A5260);
        note.setPadding(4, 20, 4, 16);
        root.addView(note, match());

        progressStatus = status("Ready");
        root.addView(progressStatus, match());
        Button faceDiagnostics = new Button(this);
        faceDiagnostics.setText("View face-output diagnostic");
        root.addView(faceDiagnostics, match());
        faceDiagnostics.setOnClickListener(v -> {
            String report = getSharedPreferences("processing_status", MODE_PRIVATE)
                    .getString("face_diagnostics", "No diagnostic yet. Run a face-swap test first.");
            new AlertDialog.Builder(this).setTitle("Private face-output check")
                    .setMessage(report + "\n\nThis report contains numeric image statistics only; no photo or video is saved here.")
                    .setPositiveButton("OK", null).show();
        });
        exportProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        exportProgress.setMax(100);
        exportProgress.setProgress(0);
        exportProgress.setVisibility(android.view.View.GONE);
        LinearLayout.LayoutParams progressParams = match();
        progressParams.setMargins(8, 0, 8, 24);
        root.addView(exportProgress, progressParams);

        processButton = new Button(this);
        processButton.setText("7. Swap face and export MP4");
        root.addView(processButton, match());
        processButton.setOnClickListener(v -> requestOutputFile());
        Button privateVideos = new Button(this);
        privateVideos.setText("View private videos");
        root.addView(privateVideos, match());
        privateVideos.setOnClickListener(v -> showPrivateVideos());
        setContentView(root);
        if (Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] { Manifest.permission.POST_NOTIFICATIONS }, 2001);
        }
    }

    private void pick(int requestCode, String mimeType) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType(mimeType);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, requestCode);
    }

    private void requestOutputFile() {
        if (faceUri == null || videoUri == null) {
            Toast.makeText(this, "Choose both a source face photo and a target video first.", Toast.LENGTH_LONG).show();
            return;
        }
        if (!modelsReady()) {
            Toast.makeText(this, "Import all three compatible AI model files first.", Toast.LENGTH_LONG).show();
            return;
        }
        showConsentConfirmation();
    }

    /**
     * Required per-export confirmation. This is a user attestation, not an automated
     * consent detector; the app must not be used for non-consensual intimate imagery
     * or sexual content involving anyone under 18.
     */
    private void showConsentConfirmation() {
        CheckBox confirmation = new CheckBox(this);
        confirmation.setText("I have permission from the people whose faces appear in the source photo and target video. I will not create non-consensual intimate imagery, sexual content involving anyone under 18, or deceptive impersonations.");
        confirmation.setTextSize(15);
        confirmation.setPadding(24, 20, 24, 20);

        AlertDialog dialog = new AlertDialog.Builder(this)
                .setTitle("Confirm authorized use")
                .setView(confirmation)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("I confirm and continue", null)
                .create();
        dialog.setOnShowListener(ignored -> {
            Button continueButton = dialog.getButton(AlertDialog.BUTTON_POSITIVE);
            continueButton.setEnabled(false);
            confirmation.setOnCheckedChangeListener((button, checked) ->
                    continueButton.setEnabled(checked));
            continueButton.setOnClickListener(view -> {
                dialog.dismiss();
                showFaceSelectionPreview();
            });
        });
        dialog.show();
    }

    private void showFaceSelectionPreview() {
        progressStatus.setText("Finding faces in the video preview…");
        ioExecutor.execute(() -> {
            MediaMetadataRetriever retriever = new MediaMetadataRetriever();
            LocalFaceDetector detector = new LocalFaceDetector();
            Bitmap preview = null;
            List<LocalFaceDetector.Detection> found = null;
            long previewTimeUs = 0L;
            try {
                retriever.setDataSource(this, videoUri);
                for (long t = 0; t <= 10_000_000L; t += 500_000L) {
                    Bitmap frame = retriever.getFrameAtTime(t, MediaMetadataRetriever.OPTION_CLOSEST);
                    if (frame == null) continue;
                    List<LocalFaceDetector.Detection> detections = Tasks.await(detector.detect(frame));
                    boolean usable = false;
                    for (LocalFaceDetector.Detection d : detections) {
                        if (d.fivePointLandmarks != null) { usable = true; break; }
                    }
                    if (usable) {
                        preview = frame;
                        found = detections;
                        previewTimeUs = t;
                        break;
                    }
                    frame.recycle();
                }
            } catch (Exception error) {
                if (preview != null && !preview.isRecycled()) preview.recycle();
                runOnUiThread(() -> finishWithError(error));
            } finally {
                detector.close();
                try { retriever.release(); } catch (Exception ignored) { }
            }
            if (preview == null || found == null) {
                runOnUiThread(() -> {
                    progressStatus.setText("No selectable face found in the first 10 seconds.");
                    Toast.makeText(this, "Try a video where the person is visible near the beginning.", Toast.LENGTH_LONG).show();
                });
                return;
            }
            Bitmap previewBitmap = preview;
            List<LocalFaceDetector.Detection> previewFaces = found;
            long chosenTimeUs = previewTimeUs;
            runOnUiThread(() -> showFaceSelectionDialog(previewBitmap, previewFaces, chosenTimeUs));
        });
    }

    private void showFaceSelectionDialog(Bitmap preview, List<LocalFaceDetector.Detection> faces, long timeUs) {
        TextView instruction = new TextView(this);
        instruction.setText("Tap the face you want to replace. Numbered boxes show detected faces.");
        instruction.setTextSize(16);
        instruction.setPadding(24, 20, 24, 16);
        FrameLayout container = new FrameLayout(this);
        final AlertDialog[] selectionDialog = new AlertDialog[1];
        FaceSelectionView selector = new FaceSelectionView(this, preview, faces, face -> {
            selectedFaceBox = new float[] {
                    face.bounds.left / (float) preview.getWidth(),
                    face.bounds.top / (float) preview.getHeight(),
                    face.bounds.right / (float) preview.getWidth(),
                    face.bounds.bottom / (float) preview.getHeight()
            };
            selectedFaceTimeUs = timeUs;
            progressStatus.setText("Target face selected");
            if (selectionDialog[0] != null) selectionDialog[0].dismiss();
            startPrivateExport();
        });
        container.addView(selector, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, (int) (getResources().getDisplayMetrics().heightPixels * 0.48f)));
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.addView(instruction, match());
        content.addView(container);
        selectionDialog[0] = new AlertDialog.Builder(this).setTitle("Select target face")
                .setView(content).setNegativeButton("Cancel", null).create();
        selectionDialog[0].setOnDismissListener(d -> { if (!preview.isRecycled()) preview.recycle(); });
        selectionDialog[0].show();
    }

    private void startPrivateExport() {
        File directory = new File(getFilesDir(), "private_videos");
        if (!directory.exists() && !directory.mkdirs()) {
            finishWithError(new IllegalStateException("Could not create private video storage."));
            return;
        }
        String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File destination = new File(directory, "FaceSwap_" + stamp + ".mp4");
        startExport(destination);
    }

    private void showPrivateVideos() {
        File directory = new File(getFilesDir(), "private_videos");
        File[] videos = directory.listFiles((dir, name) -> name.toLowerCase(Locale.ROOT).endsWith(".mp4"));
        if (videos == null || videos.length == 0) {
            new AlertDialog.Builder(this).setTitle("Private videos")
                    .setMessage("No finished videos saved yet.")
                    .setPositiveButton("OK", null).show();
            return;
        }
        java.util.Arrays.sort(videos, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
        String[] labels = new String[videos.length];
        for (int i = 0; i < videos.length; i++) {
            labels[i] = videos[i].getName() + "  •  " + android.text.format.Formatter.formatFileSize(this, videos[i].length());
        }
        new AlertDialog.Builder(this).setTitle("Private videos — tap to play")
                .setItems(labels, (dialog, which) -> showPrivateVideoPlayer(videos[which]))
                .setNegativeButton("Close", null).show();
    }

    private void showPrivateVideoPlayer(File videoFile) {
        if (videoFile == null || !videoFile.isFile() || videoFile.length() == 0L) {
            Toast.makeText(this, "This private video is missing or empty.", Toast.LENGTH_LONG).show();
            return;
        }

        VideoView videoView = new VideoView(this);
        FrameLayout playerContainer = new FrameLayout(this);
        playerContainer.setBackgroundColor(0xFF000000);
        int height = (int) (getResources().getDisplayMetrics().heightPixels * 0.48f);
        playerContainer.addView(videoView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, height));

        MediaController controls = new MediaController(this);
        controls.setAnchorView(videoView);
        videoView.setMediaController(controls);

        AlertDialog playerDialog = new AlertDialog.Builder(this)
                .setTitle(videoFile.getName())
                .setView(playerContainer)
                .setPositiveButton("Close", (dialog, which) -> {
                    videoView.stopPlayback();
                })
                .setNeutralButton("Delete", (dialog, which) -> {
                    videoView.stopPlayback();
                    if (videoFile.delete()) {
                        Toast.makeText(this, "Private video deleted.", Toast.LENGTH_SHORT).show();
                    } else {
                        Toast.makeText(this, "Could not delete this video.", Toast.LENGTH_SHORT).show();
                    }
                })
                .create();

        videoView.setOnPreparedListener(mediaPlayer -> {
            mediaPlayer.setOnVideoSizeChangedListener((mp, width, videoHeight) -> {
                android.view.ViewGroup.LayoutParams params = videoView.getLayoutParams();
                if (params != null && width > 0 && videoHeight > 0) {
                    int maxHeight = (int) (getResources().getDisplayMetrics().heightPixels * 0.48f);
                    int displayWidth = getResources().getDisplayMetrics().widthPixels - 48;
                    float ratio = Math.min(displayWidth / (float) width, maxHeight / (float) videoHeight);
                    params.width = Math.max(1, (int) (width * ratio));
                    params.height = Math.max(1, (int) (videoHeight * ratio));
                    videoView.setLayoutParams(params);
                }
            });
            mediaPlayer.setLooping(false);
            videoView.start();
        });
        videoView.setOnErrorListener((mp, what, extra) -> {
            Toast.makeText(this, "Cannot play this MP4. The export may be incomplete or use an unsupported codec.", Toast.LENGTH_LONG).show();
            return true;
        });
        playerDialog.setOnDismissListener(dialog -> videoView.stopPlayback());
        playerDialog.show();
        videoView.setVideoPath(videoFile.getAbsolutePath());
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
        if (!modelsReady()) {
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

                // Run both imported networks, not just inspect their tensor shapes.
                float[] sampleFace = new float[112 * 112 * 3];
                for (int i = 0; i < sampleFace.length; i++) {
                    sampleFace[i] = ((i % 251) / 125.0f) - 1.0f;
                }
                float[] identity = arcFace.embed(sampleFace);
                float[] mappedIdentity = ArcFaceIdentityModel.applyGeneratorMapping(identity, emap);
                float[] sampleTarget = new float[3 * 128 * 128];
                java.util.Arrays.fill(sampleTarget, 0.5f);
                float[] generated = swap.swapAlignedFace(sampleTarget, mappedIdentity);
                for (float value : generated) {
                    if (!Float.isFinite(value)) {
                        throw new IllegalStateException("The swap model returned non-finite test output.");
                    }
                }
                runOnUiThread(() -> progressStatus.setText(
                        "Both AI models passed a local test inference. Ready for a real video test."));
            } catch (Exception error) {
                runOnUiThread(() -> finishWithError(error));
            }
        });
    }

    private boolean modelsReady() {
        return ModelFileStore.isImported(this, ModelFileStore.Kind.SWAP_MODEL)
                && ModelFileStore.isImported(this, ModelFileStore.Kind.ARCFACE_MODEL)
                && ModelFileStore.isImported(this, ModelFileStore.Kind.EMAP_MATRIX);
    }

    private String getModelStatus() {
        return "Local models: swap " + (ModelFileStore.isImported(this, ModelFileStore.Kind.SWAP_MODEL) ? "ready" : "missing")
                + " | ArcFace " + (ModelFileStore.isImported(this, ModelFileStore.Kind.ARCFACE_MODEL) ? "ready" : "missing")
                + " | EMAP " + (ModelFileStore.isImported(this, ModelFileStore.Kind.EMAP_MATRIX) ? "ready" : "missing");
    }

    private void startExport(File destination) {
        processButton.setEnabled(false);
        getSharedPreferences("processing_status", MODE_PRIVATE).edit()
                .putString("state", "running").putString("message", "Starting video processing…")
                .putString("face_diagnostics", "Waiting for the first generated face…")
                .putInt("percent", 0).apply();
        progressStatus.setText("Processing video…");
        exportProgress.setVisibility(android.view.View.VISIBLE);
        exportProgress.setProgress(0);
        Intent service = new Intent(this, VideoProcessingService.class);
        service.putExtra("face", faceUri.toString());
        service.putExtra("video", videoUri.toString());
        service.putExtra("destination_file", destination.getAbsolutePath());
        service.putExtra("face_left", selectedFaceBox[0]);
        service.putExtra("face_top", selectedFaceBox[1]);
        service.putExtra("face_right", selectedFaceBox[2]);
        service.putExtra("face_bottom", selectedFaceBox[3]);
        service.putExtra("face_time_us", selectedFaceTimeUs);
        service.putExtra("authorized_use", true);
        try {
            startForegroundService(service);
            Toast.makeText(this, "Background processing started. You can turn off the screen.", Toast.LENGTH_LONG).show();
        } catch (Exception error) {
            processButton.setEnabled(true);
            finishWithError(error);
        }
    }

    private void finishWithError(Exception error) {
        processButton.setEnabled(true);
        progressStatus.setText("Export failed");
        Toast.makeText(this, error.getMessage() == null ? "Could not process the selected media." : error.getMessage(),
                Toast.LENGTH_LONG).show();
    }

    private TextView status(String text) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(14);
        view.setTextColor(0xFF303746);
        view.setPadding(8, 8, 8, 20);
        return view;
    }

    private LinearLayout.LayoutParams match() {
        return new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    @Override
    protected void onResume() {
        super.onResume();
        progressHandler.removeCallbacks(progressPoll);
        progressHandler.post(progressPoll);
    }

    @Override
    protected void onPause() {
        progressHandler.removeCallbacks(progressPoll);
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        progressHandler.removeCallbacks(progressPoll);
        ioExecutor.shutdownNow();
        super.onDestroy();
    }
}
