package com.rate5.offlinefaceswap;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

import java.io.File;
import java.io.FileInputStream;
import java.io.OutputStream;
import java.io.FileOutputStream;

public final class VideoProcessingService extends Service {
    private static final String CHANNEL = "video_processing";
    private static final int NOTIFICATION_ID = 71;
    private PowerManager.WakeLock wakeLock;

    @Override public void onCreate() {
        super.onCreate();
        createNotificationChannel();
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent == null) {
            stopSelf(startId);
            return START_NOT_STICKY;
        }
        if (!intent.getBooleanExtra("authorized_use", false)) {
            saveProgress("Blocked: confirm authorized and safe use before exporting.", 0, "failed");
            stopSelf(startId);
            return START_NOT_STICKY;
        }
        Uri face = Uri.parse(intent.getStringExtra("face"));
        Uri video = Uri.parse(intent.getStringExtra("video"));
        String destinationPath = intent.getStringExtra("destination_file");
        float[] selectedBox = new float[] { intent.getFloatExtra("face_left", -1f),
                intent.getFloatExtra("face_top", -1f), intent.getFloatExtra("face_right", -1f),
                intent.getFloatExtra("face_bottom", -1f) };
        long selectedTimeUs = intent.getLongExtra("face_time_us", 0L);
        startAsForeground();
        acquireWakeLock();
        new Thread(() -> process(face, video, destinationPath, selectedBox, selectedTimeUs, startId), "offline-faceswap").start();
        return START_NOT_STICKY;
    }

    private void startAsForeground() {
        Notification notification = buildNotification("Preparing local video processing…", 0, 0, false);
        if (Build.VERSION.SDK_INT >= 35) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING);
        } else if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(NOTIFICATION_ID, notification);
        }
    }

    private void process(Uri face, Uri video, String destinationPath, float[] selectedBox, long selectedTimeUs, int startId) {
        saveProgress("Starting local video processing…", 0, "running");
        File temporary = new File(getCacheDir(), "faceswap-export.mp4");
        if (temporary.exists()) temporary.delete();
        try {
            VideoFrameProcessor processor = new VideoFrameProcessor(this);
            try (Mp4VideoExporter exporter = new Mp4VideoExporter(this, video, temporary)) {
                int frames = processor.process(face, video, selectedBox, selectedTimeUs,
                        ModelFileStore.getFile(this, ModelFileStore.Kind.ARCFACE_MODEL),
                        ModelFileStore.getFile(this, ModelFileStore.Kind.SWAP_MODEL),
                        ModelFileStore.getFile(this, ModelFileStore.Kind.EMAP_MATRIX),
                        new VideoFrameProcessor.Listener() {
                            @Override public void onProgress(int completed, int total) {
                                saveProgress("Processing frames: " + completed + " / " + total,
                                        total <= 0 ? 0 : (int) (completed * 100L / total), "running");
                                updateNotification("Processing frames: " + completed + " / " + total,
                                        completed, total, true);
                            }
                            @Override public void onFrame(long ptsUs, Bitmap frame) throws Exception {
                                exporter.writeFrame(frame, ptsUs);
                            }
                            @Override public void onDiagnostic(String summary) {
                                getSharedPreferences("processing_status", MODE_PRIVATE).edit()
                                        .putString("face_diagnostics", summary).apply();
                            }
                        });
                if (frames == 0) throw new IllegalStateException("No video frames were processed.");
                exporter.finish();
            }
            File destination = new File(destinationPath);
            File parent = destination.getParentFile();
            if (parent == null || (!parent.exists() && !parent.mkdirs())) {
                throw new IllegalStateException("Could not create private video storage.");
            }
            try (FileInputStream input = new FileInputStream(temporary);
                 OutputStream output = new FileOutputStream(destination)) {
                byte[] buffer = new byte[1024 * 1024];
                int count;
                while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
                output.flush();
            }
            saveProgress("Export complete. Video saved in private app storage.", 100, "complete");
            updateNotification("Export complete. Video saved privately on this device.", 1, 1, false);
        } catch (Exception error) {
            String message = error.getMessage() == null ? "Video processing failed." : error.getMessage();
            saveProgress("Failed: " + message, 0, "failed");
            updateNotification("Failed: " + message, 0, 0, false);
        } finally {
            temporary.delete();
            releaseWakeLock();
            stopForeground(false);
            stopSelf(startId);
        }
    }

    private void saveProgress(String message, int percent, String state) {
        getSharedPreferences("processing_status", MODE_PRIVATE).edit()
                .putString("message", message)
                .putInt("percent", Math.max(0, Math.min(100, percent)))
                .putString("state", state)
                .apply();
    }

    private Notification buildNotification(String text, int progress, int max, boolean ongoing) {
        Notification.Builder builder = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL) : new Notification.Builder(this);
        builder.setSmallIcon(android.R.drawable.stat_sys_download)
                .setContentTitle("Offline FaceSwap")
                .setContentText(text)
                .setOnlyAlertOnce(true)
                .setOngoing(ongoing)
                .setCategory(Notification.CATEGORY_PROGRESS);
        if (max > 0) builder.setProgress(max, Math.min(progress, max), false);
        else builder.setProgress(0, 0, ongoing);
        return builder.build();
    }

    private void updateNotification(String text, int progress, int max, boolean ongoing) {
        NotificationManager manager = getSystemService(NotificationManager.class);
        if (manager != null) manager.notify(NOTIFICATION_ID, buildNotification(text, progress, max, ongoing));
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel channel = new NotificationChannel(CHANNEL,
                    "Video processing", NotificationManager.IMPORTANCE_LOW);
            channel.setDescription("Shows progress while videos are processed on this device.");
            NotificationManager manager = getSystemService(NotificationManager.class);
            if (manager != null) manager.createNotificationChannel(channel);
        }
    }

    private void acquireWakeLock() {
        PowerManager manager = getSystemService(PowerManager.class);
        if (manager != null) {
            wakeLock = manager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "OfflineFaceSwap:VideoProcessing");
            wakeLock.setReferenceCounted(false);
            wakeLock.acquire(6 * 60 * 60 * 1000L);
        }
    }

    private void releaseWakeLock() {
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        wakeLock = null;
    }

    @Override public void onDestroy() {
        releaseWakeLock();
        super.onDestroy();
    }

    @Override public IBinder onBind(Intent intent) { return null; }
}
