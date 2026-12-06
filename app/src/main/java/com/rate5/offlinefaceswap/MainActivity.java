package com.rate5.offlinefaceswap;

import android.app.Activity;
import android.content.Intent;
import android.content.ClipboardManager;
import android.content.ClipData;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.IOException;
import java.io.InputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import ai.onnxruntime.OrtException;

/** First-stage still-image test screen. Video remains untouched until image quality is checked. */
public class MainActivity extends Activity {
    private static final int PICK_SOURCE = 10;
    private static final int PICK_TARGET = 11;
    private static final int PICK_MODEL_FOLDER = 12;
    private Uri sourceImage;
    private Uri targetImage;
    private TextView sourceStatus;
    private TextView targetStatus;
    private TextView progressStatus;
    private TextView modelFolderStatus;
    private Button runButton;
    private CheckBox permissionCheck;
    private ProgressBar progressBar;
    private ImageView resultPreview;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private volatile boolean cancelled;
    private volatile boolean processing;
    private final StringBuilder diagnosticLog = new StringBuilder();
    private final Object logLock = new Object();

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(22), dp(26), dp(22), dp(28));
        page.setBackgroundColor(0xFF10141D);
        scroll.addView(page);

        TextView title = new TextView(this);
        title.setText("Offline Face Swap");
        title.setTextColor(0xFFFFFFFF);
        title.setTextSize(27);
        title.setGravity(Gravity.CENTER);
        page.addView(title, full());

        TextView intro = new TextView(this);
        intro.setText("IMAGE TEST FIRST • All face processing stays on this device");
        intro.setTextColor(0xFFB9C4D5);
        intro.setTextSize(13);
        intro.setGravity(Gravity.CENTER);
        intro.setPadding(0, dp(8), 0, dp(22));
        page.addView(intro, full());

        addHeading(page, "1. SOURCE FACE");
        Button sourceButton = makeButton("Choose source photo");
        page.addView(sourceButton, full());
        sourceStatus = addStatus(page, "No source photo selected");
        sourceButton.setOnClickListener(v -> choose(PICK_SOURCE));

        addHeading(page, "2. TARGET PHOTO");
        Button targetButton = makeButton("Choose target photo");
        page.addView(targetButton, full());
        targetStatus = addStatus(page, "No target photo selected");
        targetButton.setOnClickListener(v -> choose(PICK_TARGET));

        TextView safety = new TextView(this);
        safety.setText("Only use photos of people who have given permission. Do not use this app to create non-consensual intimate imagery or sexual imagery involving minors.");
        safety.setTextColor(0xFFFFD9A8);
        safety.setTextSize(12);
        safety.setPadding(0, dp(18), 0, dp(8));
        page.addView(safety, full());

        permissionCheck = new CheckBox(this);
        permissionCheck.setText("I have permission to use both people's likenesses.");
        permissionCheck.setTextColor(0xFFE8EDF5);
        permissionCheck.setButtonTintList(android.content.res.ColorStateList.valueOf(0xFF83B6FF));
        page.addView(permissionCheck, full());
        permissionCheck.setOnCheckedChangeListener((button, checked) -> updateRunButton());

        runButton = makeButton("Select both photos and confirm permission");
        runButton.setEnabled(false);
        page.addView(runButton, full());
        runButton.setOnClickListener(v -> startImageTest());

        progressBar = new ProgressBar(this);
        progressBar.setIndeterminate(true);
        progressBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams progressParams = full();
        progressParams.topMargin = dp(14);
        page.addView(progressBar, progressParams);
        progressStatus = addStatus(page, "Ready for an image test");
        Button copyLogsButton = makeButton("Copy Logs");
        page.addView(copyLogsButton, full());
        copyLogsButton.setOnClickListener(v -> copyDiagnosticLogs());
        appendLog("APP STARTED • " + android.os.Build.MANUFACTURER + " " + android.os.Build.MODEL + " • Android " + android.os.Build.VERSION.RELEASE);

        addHeading(page, "3. SWAP RESULT");
        resultPreview = new ImageView(this);
        resultPreview.setAdjustViewBounds(true);
        resultPreview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        resultPreview.setBackgroundColor(0xFF202938);
        page.addView(resultPreview, full());

        TextView note = new TextView(this);
        note.setText("Download the AI model files yourself and place them together in one folder. Choose that folder here; FaceSwap Studio will import and verify the files. The app never downloads models.");
        note.setTextColor(0xFF9EABBE);
        note.setTextSize(12);
        note.setPadding(0, dp(18), 0, 0);
        page.addView(note, full());
        Button findModelsButton = makeButton("Choose Model Folder");
        page.addView(findModelsButton, full());
        modelFolderStatus = addStatus(page, "No model folder selected yet");
        String savedFolder = getPreferences(MODE_PRIVATE).getString("model_tree_uri", null);
        if (savedFolder != null) modelFolderStatus.setText("Model folder selected. Its files will be imported and verified when you start the image test.");
        findModelsButton.setOnClickListener(v -> chooseModelFolder());

        setContentView(scroll);
    }

    private void choose(int request) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/*");
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, request);
    }

    private void chooseModelFolder() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
                | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION
                | Intent.FLAG_GRANT_PREFIX_URI_PERMISSION);
        startActivityForResult(intent, PICK_MODEL_FOLDER);
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        Uri selected = data.getData();
        if (request == PICK_MODEL_FOLDER) {
            try {
                int flags = data.getFlags() & (Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
                getContentResolver().takePersistableUriPermission(selected, flags);
                getPreferences(MODE_PRIVATE).edit().putString("model_tree_uri", selected.toString()).apply();
                if (modelFolderStatus != null) modelFolderStatus.setText("Folder selected. Models will be imported and verified when you start the image test.");
                appendLog("MODEL FOLDER SELECTED • SAF folder URI saved (URI hidden)");
            } catch (SecurityException error) {
                Toast.makeText(this, "Could not save folder access. Please select it again.", Toast.LENGTH_LONG).show();
            }
            return;
        }
        try {
            getContentResolver().takePersistableUriPermission(selected, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException ignored) { }
        if (request == PICK_SOURCE) {
            sourceImage = selected;
            sourceStatus.setText("Source photo selected");
        } else if (request == PICK_TARGET) {
            targetImage = selected;
            targetStatus.setText("Target photo selected");
        }
        updateRunButton();
    }

    private void updateRunButton() {
        if (runButton == null || processing) return;
        boolean ready = sourceImage != null && targetImage != null && permissionCheck.isChecked();
        runButton.setEnabled(ready);
        runButton.setText(ready ? "Run image face-swap test" : "Select both photos and confirm permission");
    }

    private void startImageTest() {
        if (processing || sourceImage == null || targetImage == null || !permissionCheck.isChecked()) return;
        final Uri source = sourceImage;
        final Uri target = targetImage;
        cancelled = false;
        processing = true;
        runButton.setEnabled(false);
        runButton.setText("Processing…");
        progressBar.setVisibility(View.VISIBLE);
        resultPreview.setImageDrawable(null);
        progressStatus.setText("Checking manually supplied model files…");
        appendLog("IMAGE TEST STARTED");

        worker.execute(() -> {
            Bitmap sourceBitmap = null;
            Bitmap targetBitmap = null;
            Bitmap outputBitmap = null;
            try {
                String savedModelFolder = getPreferences(MODE_PRIVATE).getString("model_tree_uri", null);
                if (savedModelFolder != null) {
                    appendLog("MODEL IMPORT STARTED • scanning selected folder");
                    showProgress("Importing and verifying models from your selected folder…");
                    int imported = ModelInstaller.importFromTree(this, Uri.parse(savedModelFolder),
                            new ModelInstaller.ProgressListener() {
                                @Override public void onProgress(String name, long downloaded, long total) { }
                                @Override public boolean isCancelled() { return cancelled || isFinishing(); }
                                @Override public void onModelImported(String name, long bytes) {
                                    showProgress("Found and verified existing model: " + name);
                                }
                            });
                    appendLog("MODEL IMPORT FINISHED • verified imports=" + imported);
                    showProgress(imported > 0 ? "Imported " + imported + " verified model(s). Checking all required models…"
                            : "No approved model files were imported. Checking whether required models are already installed…");
                }
                ModelInstaller.install(this,
                        new ModelInstaller.ProgressListener() {
                            private String lastModel = "";
                            private long lastShownBytes = 0;

                            @Override
                            public void onProgress(String name, long downloaded, long total) {
                                // Avoid flooding the Android UI thread with one update per 256 KB chunk.
                                boolean newModel = !name.equals(lastModel);
                                boolean complete = total > 0 && downloaded >= total;
                                if (!newModel && !complete && downloaded - lastShownBytes < 4L * 1024L * 1024L) return;
                                lastModel = name;
                                lastShownBytes = downloaded;
                                String detail = total > 0
                                        ? name + " • " + formatMb(downloaded) + " / " + formatMb(total) + " MB"
                                        : name + " • " + formatMb(downloaded) + " MB";
                                showProgress("Verifying " + name + "…");
                            }
                            @Override
                            public void onModelReused(String name, long verifiedBytes) {
                                showProgress("Verified and reusing existing model: " + name);
                            }
                            @Override
                            public boolean isCancelled() { return cancelled || isFinishing(); }
                        });
                if (cancelled || isFinishing()) return;
                appendLog("MODEL VALIDATION PASSED • loading on-device models");
                showProgress("Loading on-device AI models…");
                sourceBitmap = decodeImage(source);
                targetBitmap = decodeImage(target);
                if (sourceBitmap == null || targetBitmap == null) {
                    throw new IOException("Could not decode one of the selected photos.");
                }
                appendLog("PHOTO DECODE PASSED • source=" + sourceBitmap.getWidth() + "x" + sourceBitmap.getHeight() + " target=" + targetBitmap.getWidth() + "x" + targetBitmap.getHeight());
                try (FaceSwapEngine engine = FaceSwapEngine.open(getApplicationContext())) {
                    showProgress("Analyzing source face…");
                    float[] identity = engine.prepareSource(sourceBitmap);
                    showProgress("Detecting target face and mapping 478-point 3D mesh + 68 landmarks…");
                    outputBitmap = engine.swapImage(targetBitmap, identity);
                    appendLog("FACE SWAP COMPLETED • output=" + outputBitmap.getWidth() + "x" + outputBitmap.getHeight());
                }
                if (cancelled || isFinishing()) return;
                final Bitmap result = outputBitmap;
                outputBitmap = null;
                runOnUiThread(() -> {
                    resultPreview.setImageBitmap(result);
                    progressStatus.setText("Image test finished. Check eyes, nose, cheeks, face outline, and angle alignment.");
                    finishProgress();
                });
            } catch (Exception error) {
                String message = error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage();
                appendLog("ERROR • " + error.getClass().getName() + " • " + message);
                for (StackTraceElement frame : error.getStackTrace()) appendLog("  at " + frame.toString());
                runOnUiThread(() -> {
                    progressStatus.setText("Image test failed: " + message);
                    Toast.makeText(MainActivity.this, message, Toast.LENGTH_LONG).show();
                    finishProgress();
                });
            } finally {
                if (sourceBitmap != null && !sourceBitmap.isRecycled()) sourceBitmap.recycle();
                if (targetBitmap != null && !targetBitmap.isRecycled()) targetBitmap.recycle();
                if (outputBitmap != null && !outputBitmap.isRecycled()) outputBitmap.recycle();
            }
        });
    }


    private void appendLog(String message) {
        synchronized (logLock) {
            diagnosticLog.append(new java.text.SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", java.util.Locale.US)
                    .format(new java.util.Date())).append(" • ").append(message).append('\n');
            // Keep the most recent 500 entries so diagnostics remain small and useful.
            int lines = 0;
            for (int i = diagnosticLog.length() - 1; i >= 0; i--) {
                if (diagnosticLog.charAt(i) == '\n' && ++lines > 500) {
                    diagnosticLog.delete(0, i + 1);
                    break;
                }
            }
        }
    }

    private void copyDiagnosticLogs() {
        String report;
        synchronized (logLock) {
            report = diagnosticLog.length() == 0 ? "FaceSwap Studio: no diagnostic events recorded yet." : diagnosticLog.toString();
        }
        ClipboardManager clipboard = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
        if (clipboard != null) {
            clipboard.setPrimaryClip(ClipData.newPlainText("FaceSwap Studio diagnostics", report));
            Toast.makeText(this, "Logs copied. Paste them into ChatGPT.", Toast.LENGTH_LONG).show();
        } else {
            Toast.makeText(this, "Could not access clipboard.", Toast.LENGTH_LONG).show();
        }
    }

    private Bitmap decodeImage(Uri uri) throws IOException {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) throw new IOException("Cannot open selected photo.");
            BitmapFactory.decodeStream(input, null, bounds);
        }
        int sample = 1;
        int maxDimension = Math.max(bounds.outWidth, bounds.outHeight);
        while (maxDimension / sample > 1800) sample *= 2;
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inSampleSize = sample;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) throw new IOException("Cannot reopen selected photo.");
            return BitmapFactory.decodeStream(input, null, options);
        }
    }

    private void showProgress(String message) {
        runOnUiThread(() -> {
            if (!isFinishing()) progressStatus.setText(message);
        });
    }

    private void finishProgress() {
        processing = false;
        progressBar.setVisibility(View.GONE);
        updateRunButton();
    }

    private String formatMb(long bytes) {
        return String.valueOf(Math.max(0, bytes / (1024L * 1024L)));
    }

    @Override
    protected void onDestroy() {
        cancelled = true;
        worker.shutdownNow();
        super.onDestroy();
    }

    private void addHeading(LinearLayout parent, String value) {
        TextView heading = new TextView(this);
        heading.setText(value);
        heading.setTextColor(0xFF83B6FF);
        heading.setTextSize(12);
        heading.setPadding(0, dp(16), 0, dp(8));
        parent.addView(heading, full());
    }

    private TextView addStatus(LinearLayout parent, String value) {
        TextView status = new TextView(this);
        status.setText(value);
        status.setTextColor(0xFFB9C4D5);
        status.setTextSize(12);
        status.setPadding(dp(4), dp(7), 0, dp(5));
        parent.addView(status, full());
        return status;
    }

    private Button makeButton(String value) {
        Button button = new Button(this);
        button.setText(value);
        button.setAllCaps(false);
        return button;
    }

    private LinearLayout.LayoutParams full() {
        return new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
