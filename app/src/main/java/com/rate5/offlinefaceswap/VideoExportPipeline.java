package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;

import ai.onnxruntime.OrtException;

import java.io.File;
import java.io.IOException;

/**
 * Coordinates frame processing, H.264 encoding and AAC audio remux into one MP4.
 * Experimental: requires device-level codec and playback validation.
 */
public final class VideoExportPipeline {
    private static final int DEFAULT_BITRATE = 4_000_000;

    public interface ProgressListener extends VideoFrameSequenceProcessor.ProgressListener {
        void onStage(String stage);
    }

    public static final class ExportResult {
        public final File outputFile;
        public final int framesProcessed;
        public final int fps;
        public final long durationMs;

        private ExportResult(File outputFile, int framesProcessed, int fps, long durationMs) {
            this.outputFile = outputFile;
            this.framesProcessed = framesProcessed;
            this.fps = fps;
            this.durationMs = durationMs;
        }
    }

    private final Context context;
    private final TargetFrameProcessor frameProcessor;

    public VideoExportPipeline(Context context, TargetFrameProcessor frameProcessor) {
        if (context == null || frameProcessor == null) {
            throw new IllegalArgumentException("Context and frame processor are required.");
        }
        this.context = context.getApplicationContext();
        this.frameProcessor = frameProcessor;
    }

    /**
     * Exports to finalOutput. Temporary silent video is created beside the destination,
     * then original AAC audio is copied into the final MP4 when present.
     */
    public ExportResult export(Uri sourceVideo, float[] sourceIdentity, File finalOutput,
                               ProgressListener progress) throws IOException, OrtException {
        if (sourceVideo == null || sourceIdentity == null || sourceIdentity.length != 512
                || finalOutput == null || progress == null) {
            throw new IOException("Source video, 512D identity, output file and progress listener are required.");
        }
        File parent = finalOutput.getAbsoluteFile().getParentFile();
        if (parent == null || (!parent.exists() && !parent.mkdirs())) {
            throw new IOException("Could not create the output directory.");
        }
        if (finalOutput.exists() && !finalOutput.delete()) {
            throw new IOException("Could not replace the existing output file.");
        }
        File silentVideo = File.createTempFile("faceswap-video-", ".mp4", parent);
        boolean success = false;
        try {
            progress.onStage("Preparing video encoder");
            int[] size = determineOutputSize(sourceVideo);
            try (VideoMp4Encoder encoder = new VideoMp4Encoder(
                    silentVideo, size[0], size[1],
                    VideoFrameSequenceProcessor.DEFAULT_OUTPUT_FPS, DEFAULT_BITRATE)) {
                VideoFrameSequenceProcessor processor =
                        new VideoFrameSequenceProcessor(context, frameProcessor);
                progress.onStage("Processing and encoding frames");
                VideoFrameSequenceProcessor.Result frameResult =
                        processor.process(sourceVideo, sourceIdentity, encoder, progress);
                progress.onStage("Finalizing video and preserving audio");
                encoder.finish();
                File completed = Mp4AudioRemuxer.combine(context, silentVideo, sourceVideo, finalOutput);
                success = true;
                progress.onStage("Export complete");
                return new ExportResult(completed, frameResult.framesProcessed,
                        frameResult.outputFps, frameResult.durationMs);
            }
        } finally {
            if (silentVideo.exists()) {
                //noinspection ResultOfMethodCallIgnored
                silentVideo.delete();
            }
            if (!success && finalOutput.exists()) {
                //noinspection ResultOfMethodCallIgnored
                finalOutput.delete();
            }
        }
    }

    private int[] determineOutputSize(Uri sourceVideo) throws IOException {
        try (VideoFrameReader reader = VideoFrameReader.open(context, sourceVideo)) {
            Bitmap first = reader.getFrameAtMs(0L);
            try {
                int width = first.getWidth();
                int height = first.getHeight();
                int longest = Math.max(width, height);
                float scale = Math.min(1.0f,
                        VideoFrameSequenceProcessor.DEFAULT_MAX_EDGE / (float) longest);
                int outputWidth = Math.max(2, Math.round(width * scale) & ~1);
                int outputHeight = Math.max(2, Math.round(height * scale) & ~1);
                return new int[]{outputWidth, outputHeight};
            } finally {
                if (!first.isRecycled()) first.recycle();
            }
        }
    }
}
