package com.rate5.offlinefaceswap.engine;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;

/**
 * Sampled-frame video export pipeline: local face swap -> H.264 MP4 -> original audio mux.
 * Run from a background worker. This is a preview exporter, not frame-accurate.
 */
public final class VideoFaceSwapExport {
    public interface ProgressListener {
        void onProgress(int percent);
    }

    private final FaceSwapEngine engine;
    private volatile boolean cancelled;

    public VideoFaceSwapExport(FaceSwapEngine engine) {
        if (engine == null) throw new IllegalArgumentException("Face-swap engine is required");
        this.engine = engine;
    }

    public void cancel() {
        cancelled = true;
    }

    public File export(Context context, Uri sourceImageUri, Uri targetVideoUri,
                       File outputMp4, long frameIntervalMs, int maxWidth,
                       ProgressListener progress) throws Exception {
        if (context == null || sourceImageUri == null || targetVideoUri == null || outputMp4 == null) {
            throw new IllegalArgumentException("Source photo, target video and output file are required");
        }
        if (!engine.isInitialized()) throw new IllegalStateException("Initialize AI models first");
        if (frameIntervalMs < 40 || frameIntervalMs > 2000) {
            throw new IllegalArgumentException("Frame interval must be 40–2000 ms");
        }
        cancelled = false;
        Bitmap source = decodeSource(context, sourceImageUri, 1600);
        if (source == null) throw new IOException("Unable to decode source face photo");

        File parent = outputMp4.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            source.recycle();
            throw new IOException("Unable to create export folder");
        }
        File silentVideo = new File(parent == null ? outputMp4.getAbsoluteFile().getParentFile() : parent,
                outputMp4.getName() + ".video-only.mp4");
        // Detect and embed the source face once, then reuse its identity vector for every frame.
        final float[] sourceEmbedding;
        try {
            sourceEmbedding = engine.prepareSourceEmbedding(source);
        } catch (Exception e) {
            source.recycle();
            throw e;
        }
        Mp4VideoEncoder[] encoderHolder = new Mp4VideoEncoder[1];
        boolean encoded = false;
        try (VideoFrameReader reader = new VideoFrameReader(context, targetVideoUri)) {
            final long durationUs = reader.getDurationUs();
            final int fps = Math.max(1, Math.min(30, (int) (1000L / frameIntervalMs)));
            reader.readFrames(frameIntervalMs, maxWidth, (timeUs, frame) -> {
                if (cancelled || Thread.currentThread().isInterrupted()) {
                    throw new InterruptedException("Video export cancelled");
                }
                Bitmap swapped = engine.swapWithEmbedding(frame, sourceEmbedding);
                try {
                    if (encoderHolder[0] == null) {
                        int w = swapped.getWidth() & ~1;
                        int h = swapped.getHeight() & ~1;
                        int bitrate = Math.max(1000000, Math.min(8000000, w * h * fps / 5));
                        encoderHolder[0] = new Mp4VideoEncoder(silentVideo, w, h, fps, bitrate);
                    }
                    encoderHolder[0].encodeFrame(swapped, timeUs);
                } finally {
                    if (swapped != null && !swapped.isRecycled()) swapped.recycle();
                }
            }, (timeUs, ignored) -> {
                if (cancelled) return;
                if (progress != null) {
                    int value = durationUs <= 0 ? 100 :
                            (int) Math.min(95, (timeUs * 95L) / durationUs);
                    progress.onProgress(value);
                }
            });
            if (encoderHolder[0] == null) throw new IOException("No video frames could be decoded");
            encoderHolder[0].finish();
            encoded = true;
        } finally {
            source.recycle();
            if (encoderHolder[0] != null) encoderHolder[0].close();
            if (!encoded && silentVideo.exists()) silentVideo.delete();
        }

        if (cancelled) {
            if (silentVideo.exists()) silentVideo.delete();
            throw new InterruptedException("Video export cancelled");
        }
        try {
            Mp4AudioMuxer.mux(context, Uri.fromFile(silentVideo), targetVideoUri, outputMp4);
            if (progress != null) progress.onProgress(100);
            return outputMp4;
        } finally {
            if (silentVideo.exists()) silentVideo.delete();
        }
    }


    private static Bitmap decodeSource(Context context, Uri uri, int maxDimension) throws IOException {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream in = context.getContentResolver().openInputStream(uri)) {
            if (in == null) throw new IOException("Cannot open source photo");
            BitmapFactory.decodeStream(in, null, bounds);
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) throw new IOException("Invalid source photo");
        int sample = 1;
        while (Math.max(bounds.outWidth / sample, bounds.outHeight / sample) > maxDimension) sample *= 2;
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inSampleSize = sample;
        try (InputStream in = context.getContentResolver().openInputStream(uri)) {
            if (in == null) throw new IOException("Cannot reopen source photo");
            return BitmapFactory.decodeStream(in, null, options);
        }
    }
}
