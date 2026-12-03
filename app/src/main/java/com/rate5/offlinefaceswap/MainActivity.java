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
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int PICK_FACE = 1001;
    private static final int PICK_VIDEO = 1002;
    private static final int PICK_SWAP_MODEL = 1003;
    private static final int PICK_ARCFACE_MODEL = 1004;
    private static final int PICK_EMAP = 1005;
    private static final int PICK_OUTPUT = 1006;

    private TextView faceStatus, videoStatus, progressStatus, modelStatus;
    private Button processButton;
    private Uri faceUri, videoUri;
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

        processButton = new Button(this);
        processButton.setText("7. Swap face and export MP4");
        root.addView(processButton, match());
        processButton.setOnClickListener(v -> requestOutputFile());
        setContentView(root);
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
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("video/mp4");
        intent.putExtra(Intent.EXTRA_TITLE, "Offline-FaceSwap.mp4");
        startActivityForResult(intent, PICK_OUTPUT);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        Uri selected = data.getData();
        try {
            getContentResolver().takePersistableUriPermission(selected,
                    (requestCode == PICK_OUTPUT ? Intent.FLAG_GRANT_WRITE_URI_PERMISSION : Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            | Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException ignored) { }

        if (requestCode == PICK_FACE) {
            faceUri = selected;
            faceStatus.setText("Face photo selected");
        } else if (requestCode == PICK_VIDEO) {
            videoUri = selected;
            videoStatus.setText("Target video selected");
        } else if (requestCode == PICK_OUTPUT) {
            startExport(selected);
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

    private void startExport(Uri destination) {
        processButton.setEnabled(false);
        progressStatus.setText("Preparing local video swap…");
        final Uri selectedFace = faceUri;
        final Uri selectedVideo = videoUri;
        ioExecutor.execute(() -> {
            File temporary = new File(getCacheDir(), "faceswap-export.mp4");
            if (temporary.exists()) temporary.delete();
            try {
                VideoFrameProcessor processor = new VideoFrameProcessor(this);
                try (Mp4VideoExporter exporter = new Mp4VideoExporter(this, selectedVideo, temporary)) {
                    int frames = processor.process(selectedFace, selectedVideo,
                            ModelFileStore.getFile(this, ModelFileStore.Kind.ARCFACE_MODEL),
                            ModelFileStore.getFile(this, ModelFileStore.Kind.SWAP_MODEL),
                            ModelFileStore.getFile(this, ModelFileStore.Kind.EMAP_MATRIX),
                            new VideoFrameProcessor.Listener() {
                                @Override public void onProgress(int completed, int total) {
                                    runOnUiThread(() -> progressStatus.setText(
                                            "Swapping and encoding frames: " + completed + " / " + total));
                                }
                                @Override public void onFrame(long ptsUs, Bitmap frame) throws Exception {
                                    exporter.writeFrame(frame, ptsUs);
                                }
                            });
                    if (frames == 0) throw new IllegalStateException("No video frames were processed.");
                    exporter.finish();
                }
                try (InputStream input = new FileInputStream(temporary);
                     OutputStream output = getContentResolver().openOutputStream(destination, "w")) {
                    if (output == null) throw new IllegalStateException("Could not open the selected MP4 destination.");
                    byte[] buffer = new byte[1024 * 1024];
                    int count;
                    while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
                    output.flush();
                }
                temporary.delete();
                runOnUiThread(() -> {
                    progressStatus.setText("MP4 export completed on this device.");
                    processButton.setEnabled(true);
                    Toast.makeText(this, "Face-swap video saved.", Toast.LENGTH_LONG).show();
                });
            } catch (Exception error) {
                temporary.delete();
                runOnUiThread(() -> finishWithError(error));
            }
        });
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
    protected void onDestroy() {
        ioExecutor.shutdownNow();
        super.onDestroy();
    }
}
