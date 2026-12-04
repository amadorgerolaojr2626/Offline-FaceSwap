package com.rate5.offlinefaceswap;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

public class MainActivity extends Activity {
    private static final int PICK_SOURCE = 10;
    private static final int PICK_TARGET = 11;
    private Uri sourceImage;
    private Uri targetVideo;
    private TextView sourceStatus;
    private TextView targetStatus;
    private Button startButton;
    private CheckBox permissionCheck;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(24), dp(32), dp(24), dp(24));
        page.setBackgroundColor(0xFF10141D);

        TextView title = new TextView(this);
        title.setText("FaceFusion Android");
        title.setTextColor(0xFFFFFFFF);
        title.setTextSize(28);
        title.setGravity(Gravity.CENTER);
        page.addView(title, full());

        TextView intro = new TextView(this);
        intro.setText("Offline-first face editing foundation");
        intro.setTextColor(0xFFB9C4D5);
        intro.setTextSize(15);
        intro.setGravity(Gravity.CENTER);
        intro.setPadding(0, dp(8), 0, dp(28));
        page.addView(intro, full());

        addHeading(page, "1. SOURCE FACE");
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
        safety.setText("Only use media you own or have permission to edit. Never create non-consensual intimate imagery or sexual imagery involving minors.");
        safety.setTextColor(0xFFFFD9A8);
        safety.setTextSize(13);
        safety.setPadding(0, dp(20), 0, dp(8));
        page.addView(safety, full());

        permissionCheck = new CheckBox(this);
        permissionCheck.setText("I have permission to use the selected people's likenesses.");
        permissionCheck.setTextColor(0xFFE8EDF5);
        permissionCheck.setButtonTintList(android.content.res.ColorStateList.valueOf(0xFF83B6FF));
        page.addView(permissionCheck, full());
        permissionCheck.setOnCheckedChangeListener((button, checked) -> updateStart());

        startButton = makeButton("Processing engine not installed");
        startButton.setEnabled(false);
        page.addView(startButton, full());
        startButton.setOnClickListener(v ->
            Toast.makeText(this, "The on-device AI engine is not integrated in this foundation build yet.", Toast.LENGTH_LONG).show()
        );

        TextView footer = new TextView(this);
        footer.setText("FOUNDATION BUILD  •  MEDIA STAYS ON YOUR DEVICE");
        footer.setTextColor(0xFF7F8A9B);
        footer.setTextSize(11);
        footer.setGravity(Gravity.CENTER);
        footer.setPadding(0, dp(24), 0, 0);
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

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        Uri selected = data.getData();
        try {
            getContentResolver().takePersistableUriPermission(selected, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException ignored) { }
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
        startButton.setEnabled(false);
        startButton.setText(ready ? "AI engine integration pending" : "Select media and confirm permission");
    }

    private void addHeading(LinearLayout parent, String value) {
        TextView heading = new TextView(this);
        heading.setText(value);
        heading.setTextColor(0xFF83B6FF);
        heading.setTextSize(12);
        heading.setPadding(0, dp(14), 0, dp(8));
        parent.addView(heading, full());
    }

    private TextView addStatus(LinearLayout parent, String value) {
        TextView status = new TextView(this);
        status.setText(value);
        status.setTextColor(0xFFB9C4D5);
        status.setTextSize(13);
        status.setPadding(dp(4), dp(8), 0, dp(4));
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
        return new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
