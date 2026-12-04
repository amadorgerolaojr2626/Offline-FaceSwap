package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.media.Image;
import android.os.Build;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.concurrent.TimeUnit;

/**
 * AVC/H.264 MP4 video-only encoder. Accepts processed bitmaps sequentially.
 * Audio muxing is deliberately a separate next stage.
 */
public final class VideoMp4Encoder implements VideoFrameSequenceProcessor.FrameSink, AutoCloseable {
    private static final long TIMEOUT_US = 10_000L;
    private final File outputFile;
    private final int width;
    private final int height;
    private final int fps;
    private final MediaCodec codec;
    private final MediaMuxer muxer;
    private final int inputColorFormat;
    private boolean muxerStarted;
    private boolean inputEnded;
    private boolean finished;
    private int videoTrack = -1;
    private long lastPtsUs = -1L;

    public VideoMp4Encoder(File outputFile, int width, int height, int fps, int bitrate)
            throws IOException {
        if (outputFile == null || width < 2 || height < 2 || fps < 1 || fps > 30 || bitrate < 250_000) {
            throw new IllegalArgumentException("Invalid MP4 encoder configuration.");
        }
        this.outputFile = outputFile;
        this.width = width & ~1;
        this.height = height & ~1;
        this.fps = fps;
        MediaCodec selected = null;
        MediaMuxer createdMuxer = null;
        int selectedColor = -1;
        try {
            MediaFormat format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC,
                    this.width, this.height);
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
            format.setInteger(MediaFormat.KEY_BIT_RATE, bitrate);
            format.setInteger(MediaFormat.KEY_FRAME_RATE, fps);
            format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2);
            selected = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
            selected.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            selectedColor = MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible;
            selected.start();
            createdMuxer = new MediaMuxer(outputFile.getAbsolutePath(),
                    MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        } catch (Exception error) {
            if (selected != null) {
                try { selected.stop(); } catch (Exception ignored) { }
                try { selected.release(); } catch (Exception ignored) { }
            }
            if (createdMuxer != null) {
                try { createdMuxer.release(); } catch (Exception ignored) { }
            }
            if (error instanceof IOException) throw (IOException) error;
            throw new IOException("Could not initialize the device H.264 encoder.", error);
        }
        this.codec = selected;
        this.muxer = createdMuxer;
        this.inputColorFormat = selectedColor;
    }

    @Override
    public void onFrame(long presentationTimeUs, Bitmap processedFrame) throws IOException {
        if (finished || inputEnded || processedFrame == null || processedFrame.isRecycled()) {
            throw new IOException("Encoder is not accepting frames.");
        }
        if (processedFrame.getWidth() != width || processedFrame.getHeight() != height) {
            throw new IOException("All encoded frames must have the configured output dimensions.");
        }
        if (presentationTimeUs < 0 || presentationTimeUs <= lastPtsUs) {
            throw new IOException("Frame timestamps must increase monotonically.");
        }
        try {
            int inputIndex = codec.dequeueInputBuffer(TIMEOUT_US);
            while (inputIndex < 0) {
                drain(false);
                inputIndex = codec.dequeueInputBuffer(TIMEOUT_US);
            }
            Image image = codec.getInputImage(inputIndex);
            if (image == null) throw new IOException("Flexible YUV input image is unavailable.");
            try {
                writeBitmapToYuv420(processedFrame, image);
            } finally {
                image.close();
            }
            codec.queueInputBuffer(inputIndex, 0, width * height * 3 / 2,
                    presentationTimeUs, 0);
            lastPtsUs = presentationTimeUs;
            drain(false);
        } catch (IOException error) {
            throw error;
        } catch (Exception error) {
            throw new IOException("Could not encode a processed video frame.", error);
        }
    }

    public File finish() throws IOException {
        if (finished) return outputFile;
        try {
            int inputIndex = codec.dequeueInputBuffer(TIMEOUT_US);
            while (inputIndex < 0) {
                drain(false);
                inputIndex = codec.dequeueInputBuffer(TIMEOUT_US);
            }
            codec.queueInputBuffer(inputIndex, 0, 0,
                    Math.max(0L, lastPtsUs + 1L), MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            inputEnded = true;
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
            while (true) {
                drain(true);
                if (System.nanoTime() > deadline) {
                    throw new IOException("Timed out while finalizing the MP4 video stream.");
                }
                if (outputEos) break;
            }
            if (!muxerStarted || !outputFile.isFile() || outputFile.length() <= 0) {
                throw new IOException("The encoder did not produce a valid MP4 video stream.");
            }
            muxer.stop();
            muxerStarted = false;
            finished = true;
            return outputFile;
        } catch (IOException error) {
            throw error;
        } catch (Exception error) {
            throw new IOException("Could not finalize the MP4 file.", error);
        }
    }

    private boolean outputEos;

    private void drain(boolean waitForOutput) throws IOException {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            int outputIndex = codec.dequeueOutputBuffer(info, waitForOutput ? TIMEOUT_US : 0);
            if (outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER) return;
            if (outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (muxerStarted) throw new IOException("Encoder output format changed unexpectedly.");
                videoTrack = muxer.addTrack(codec.getOutputFormat());
                muxer.start();
                muxerStarted = true;
                continue;
            }
            if (outputIndex < 0) continue;
            ByteBuffer encoded = codec.getOutputBuffer(outputIndex);
            if (encoded != null && info.size > 0) {
                if (!muxerStarted) {
                    codec.releaseOutputBuffer(outputIndex, false);
                    throw new IOException("Encoder produced data before its output format.");
                }
                encoded.position(info.offset);
                encoded.limit(info.offset + info.size);
                muxer.writeSampleData(videoTrack, encoded, info);
            }
            boolean eos = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
            codec.releaseOutputBuffer(outputIndex, false);
            if (eos) {
                outputEos = true;
                return;
            }
        }
    }

    private void writeBitmapToYuv420(Bitmap bitmap, Image image) throws IOException {
        Image.Plane[] planes = image.getPlanes();
        if (planes == null || planes.length != 3) {
            throw new IOException("Encoder input does not expose three YUV planes.");
        }
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        ByteBuffer y = planes[0].getBuffer();
        ByteBuffer u = planes[1].getBuffer();
        ByteBuffer v = planes[2].getBuffer();
        int yRow = planes[0].getRowStride(), yPixel = planes[0].getPixelStride();
        int uRow = planes[1].getRowStride(), uPixel = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride(), vPixel = planes[2].getPixelStride();
        for (int row = 0; row < height; row++) {
            for (int col = 0; col < width; col++) {
                int c = pixels[row * width + col];
                int r = (c >> 16) & 255, g = (c >> 8) & 255, b = c & 255;
                int yy = clamp(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
                y.put(row * yRow + col * yPixel, (byte) yy);
                if ((row & 1) == 0 && (col & 1) == 0) {
                    int uu = clamp(((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
                    int vv = clamp(((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
                    u.put((row / 2) * uRow + (col / 2) * uPixel, (byte) uu);
                    v.put((row / 2) * vRow + (col / 2) * vPixel, (byte) vv);
                }
            }
        }
    }

    private static int clamp(int value) {
        return Math.max(0, Math.min(255, value));
    }

    @Override
    public void close() {
        try { codec.stop(); } catch (Exception ignored) { }
        try { codec.release(); } catch (Exception ignored) { }
        try { if (muxerStarted) muxer.stop(); } catch (Exception ignored) { }
        try { muxer.release(); } catch (Exception ignored) { }
    }
}
