package com.rate5.offlinefaceswap;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

public class MainActivity extends Activity {
    private static final int PICK_FACE = 1001;
    private static final int PICK_VIDEO = 1002;
    private TextView faceStatus;
    private TextView videoStatus;
    private Uri faceUri;
    private Uri videoUri;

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
        note.setText("Prototype build: the AI face-swap engine is not connected yet. This version checks the app screen and media selection.");
        note.setTextSize(13);
        note.setTextColor(0xFF6A5260);
        note.setPadding(4, 28, 4, 20);
        root.addView(note, match());

        Button process = new Button(this);
        process.setText("Start face swap");
        root.addView(process, match());
        process.setOnClickListener(v -> {
            if (faceUri == null || videoUri == null) {
                Toast.makeText(this, "Select both a face photo and a video first.", Toast.LENGTH_LONG).show();
            } else {
                Toast.makeText(this, "Media selected. The AI processing engine is the next development step.", Toast.LENGTH_LONG).show();
            }
        });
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
}
