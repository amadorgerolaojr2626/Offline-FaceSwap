package com.rate5.offlinefaceswap;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.core.content.FileProvider;

import com.rate5.offlinefaceswap.engine.FaceSwapEngine;
import com.rate5.offlinefaceswap.engine.VideoFaceSwapExport;

import java.io.File;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int PICK_SOURCE = 10;
    private static final int PICK_TARGET = 11;
    private Uri sourceImage;
    private Uri targetVideo;
    private TextView sourceStatus, targetStatus, workStatus;
    private Button startButton;
    private CheckBox permissionCheck;
    private ProgressBar progressBar;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private volatile VideoFaceSwapExport activeExport;
    private volatile boolean working;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(24), dp(28), dp(24), dp(24));
        page.setBackgroundColor(0xFF10141D);

        TextView title = new TextView(this);
        title.setText("Offline Face Swap");
        title.setTextColor(0xFFFFFFFF);
        title.setTextSize(27);
        title.setGravity(Gravity.CENTER);
        page.addView(title, full());

        TextView intro = new TextView(this);
        intro.setText("Choose a source face and a target video. First use requires downloading AI models.");
        intro.setTextColor(0xFFB9C4D5);
        intro.setTextSize(14);
        intro.setGravity(Gravity.CENTER);
        intro.setPadding(0, dp(8), 0, dp(20));
        page.addView(intro, full());

        addHeading(page, "1. SOURCE FACE PHOTO");
        Button sourceButton = makeButton("Choose source photo");
        page.addView(sourceButton, full());
        sourceStatus = addStatus(page, "No photo selected");
        sourceButton.setOnClickListener(v -> choose(PICK_SOURCE, "image/*"));

        addHeading(page, "2. TARGET VIDEO");
        Button targetButton = makeButton("Choose target video");
        page.addView(targetButton, full());
        targetStatus = addStatus(page, "No video selected");
        targetButton.setOnClickListener(v -> choose(PICK_TARGET, "video/*"));

        TextView safety = new TextView(this);
        safety.setText("Use only media you own or have permission to edit. Never create non-consensual intimate imagery or sexual imagery involving minors.");
        safety.setTextColor(0xFFFFD9A8);
        safety.setTextSize(12);
        safety.setPadding(0, dp(16), 0, dp(6));
        page.addView(safety, full());

        permissionCheck = new CheckBox(this);
        permissionCheck.setText("I have permission to use the selected people's likenesses.");
        permissionCheck.setTextColor(0xFFE8EDF5);
        permissionCheck.setButtonTintList(android.content.res.ColorStateList.valueOf(0xFF83B6FF));
        page.addView(permissionCheck, full());
        permissionCheck.setOnCheckedChangeListener((b, checked) -> updateStart());

        startButton = makeButton("Select media to begin");
        startButton.setEnabled(false);
        page.addView(startButton, full());
        startButton.setOnClickListener(v -> startExport());

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setProgress(0);
        progressBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams progressParams = full();
        progressParams.topMargin = dp(16);
        page.addView(progressBar, progressParams);
        workStatus = addStatus(page, "Ready");
        TextView footer = new TextView(this);
        footer.setText("PROCESSING ON THIS DEVICE AFTER MODEL DOWNLOAD");
        footer.setTextColor(0xFF7F8A9B);
        footer.setTextSize(10);
        footer.setGravity(Gravity.CENTER);
        footer.setPadding(0, dp(18), 0, 0);
        page.addView(footer, full());
        setContentView(page);
    }

    private void choose(int request, String type) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType(type);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, request);
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        Uri selected = data.getData();
        try { getContentResolver().takePersistableUriPermission(selected, Intent.FLAG_GRANT_READ_URI_PERMISSION); }
        catch (SecurityException ignored) { }
        if (request == PICK_SOURCE) {
            sourceImage = selected;
            sourceStatus.setText("Source photo selected");
        } else if (request == PICK_TARGET) {
            targetVideo = selected;
            targetStatus.setText("Target video selected");
        }
        updateStart();
    }

    private void updateStart() {
        boolean ready = sourceImage != null && targetVideo != null && permissionCheck.isChecked();
        startButton.setEnabled(ready && !working);
        if (!working) startButton.setText(ready ? "Start video face swap" : "Select media and confirm permission");
    }

    private void startExport() {
        if (working || sourceImage == null || targetVideo == null || !permissionCheck.isChecked()) return;
        working = true;
        updateStart();
        progressBar.setProgress(0);
        progressBar.setVisibility(View.VISIBLE);
        workStatus.setText("Loading AI models. First run downloads several large model files; keep internet connected.");
        final Uri source = sourceImage;
        final Uri target = targetVideo;
        executor.execute(() -> {
            File output = null;
            try {
                FaceSwapEngine engine = new FaceSwapEngine(getApplicationContext());
                engine.initialize();
                runOnUiThread(() -> workStatus.setText("Models ready. Processing sampled video frames..."));
                File movies = getExternalFilesDir(Environment.DIRECTORY_MOVIES);
                if (movies == null) throw new IllegalStateException("App video storage is unavailable");
                output = new File(movies, "FaceSwap_" + System.currentTimeMillis() + ".mp4");
                VideoFaceSwapExport exporter = new VideoFaceSwapExport(engine);
                activeExport = exporter;
                File completed = exporter.export(getApplicationContext(), source, target, output,
                        100L, 1280, percent -> runOnUiThread(() -> {
                            progressBar.setProgress(percent);
                            workStatus.setText("Processing video: " + percent + "%");
                        }));
                activeExport = null;
                Uri shareUri = FileProvider.getUriForFile(this,
                        getPackageName() + ".fileprovider", completed);
                runOnUiThread(() -> {
                    working = false;
                    progressBar.setVisibility(View.GONE);
                    workStatus.setText("Finished. Your MP4 is ready to share.");
                    updateStart();
                    Intent share = new Intent(Intent.ACTION_SEND);
                    share.setType("video/mp4");
                    share.putExtra(Intent.EXTRA_STREAM, shareUri);
                    share.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    startActivity(Intent.createChooser(share, "Share face-swapped video"));
                });
            } catch (Exception error) {
                if (output != null && output.exists()) output.delete();
                String message = error.getMessage() == null ? error.toString() : error.getMessage();
                runOnUiThread(() -> {
                    working = false;
                    activeExport = null;
                    progressBar.setVisibility(View.GONE);
                    workStatus.setText("Failed: " + message);
                    updateStart();
                    new android.app.AlertDialog.Builder(this)
                            .setTitle("Face swap failed")
                            .setMessage(message)
                            .setPositiveButton("OK", null)
                            .show();
                });
            }
        });
    }

    private void addHeading(LinearLayout parent, String value) {
        TextView heading = new TextView(this);
        heading.setText(value); heading.setTextColor(0xFF83B6FF);
        heading.setTextSize(12); heading.setPadding(0, dp(12), 0, dp(6));
        parent.addView(heading, full());
    }
    private TextView addStatus(LinearLayout parent, String value) {
        TextView status = new TextView(this);
        status.setText(value); status.setTextColor(0xFFB9C4D5);
        status.setTextSize(13); status.setPadding(dp(4), dp(6), 0, dp(3));
        parent.addView(status, full()); return status;
    }
    private Button makeButton(String value) {
        Button button = new Button(this); button.setText(value); button.setAllCaps(false); return button;
    }
    private LinearLayout.LayoutParams full() {
        return new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
    }
    private int dp(int value) { return Math.round(value * getResources().getDisplayMetrics().density); }

    @Override protected void onDestroy() {
        if (activeExport != null) activeExport.cancel();
        executor.shutdownNow();
        super.onDestroy();
    }
}