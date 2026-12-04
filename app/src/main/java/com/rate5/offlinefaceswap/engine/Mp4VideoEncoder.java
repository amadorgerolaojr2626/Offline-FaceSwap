package com.rate5.offlinefaceswap.engine;

import android.graphics.Bitmap;
import android.graphics.Rect;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.media.Image;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;

/**
 * Encodes processed bitmaps to an H.264 MP4 video-only file.
 * Feed frames in increasing presentation-timestamp order, then call finish().
 * The resulting file can be passed to Mp4AudioMuxer to restore source audio.
 */
public final class Mp4VideoEncoder implements AutoCloseable {
    private static final String MIME = "video/avc";
    private static final long TIMEOUT_US = 10000;

    private final int width;
    private final int height;
    private final File outputFile;
    private MediaCodec codec;
    private MediaMuxer muxer;
    private int videoTrack = -1;
    private boolean muxerStarted;
    private boolean inputEnded;
    private boolean finished;
    private long lastPtsUs = -1;

    public Mp4VideoEncoder(File outputFile, int width, int height,
                           int frameRate, int bitRate) throws IOException {
        if (outputFile == null || width < 2 || height < 2
                || frameRate < 1 || frameRate > 60 || bitRate < 250000) {
            throw new IllegalArgumentException("Invalid video encoder settings");
        }
        this.outputFile = outputFile;
        this.width = width & ~1;
        this.height = height & ~1;
        if (this.width < 2 || this.height < 2) {
            throw new IllegalArgumentException("Video dimensions must be at least 2 pixels");
        }

        MediaFormat format = MediaFormat.createVideoFormat(MIME, this.width, this.height);
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        format.setInteger(MediaFormat.KEY_BIT_RATE, bitRate);
        format.setInteger(MediaFormat.KEY_FRAME_RATE, frameRate);
        format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2);

        try {
            File parent = outputFile.getParentFile();
            if (parent != null && !parent.exists() && !parent.mkdirs()) {
                throw new IOException("Unable to create output directory");
            }
            if (outputFile.exists() && !outputFile.delete()) {
                throw new IOException("Unable to replace output file");
            }
            codec = MediaCodec.createEncoderByType(MIME);
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            codec.start();
            muxer = new MediaMuxer(outputFile.getAbsolutePath(),
                    MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        } catch (IOException | RuntimeException error) {
            release();
            if (error instanceof IOException) throw (IOException) error;
            throw new IOException("Unable to initialize H.264 video encoder", error);
        }
    }

    public synchronized void encodeFrame(Bitmap bitmap, long presentationTimeUs)
            throws IOException {
        if (finished || inputEnded) throw new IllegalStateException("Encoder is already finished");
        if (bitmap == null || bitmap.isRecycled()) throw new IllegalArgumentException("Frame bitmap is invalid");
        if (presentationTimeUs < 0 || presentationTimeUs <= lastPtsUs) {
            throw new IllegalArgumentException("Frame timestamps must increase");
        }

        int inputIndex;
        while ((inputIndex = codec.dequeueInputBuffer(TIMEOUT_US)) < 0) {
            drain(false);
        }
        Image image = codec.getInputImage(inputIndex);
        if (image == null) {
            throw new IOException("Encoder does not expose flexible YUV input images");
        }
        try {
            writeYuv420(bitmap, image);
        } finally {
            image.close();
        }
        codec.queueInputBuffer(inputIndex, 0, 0, presentationTimeUs, 0);
        lastPtsUs = presentationTimeUs;
        drain(false);
    }

    public synchronized File finish() throws IOException {
        if (finished) return outputFile;
        if (!inputEnded) {
            int inputIndex;
            while ((inputIndex = codec.dequeueInputBuffer(TIMEOUT_US)) < 0) {
                drain(false);
            }
            codec.queueInputBuffer(inputIndex, 0, 0,
                    Math.max(0, lastPtsUs + 1), MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            inputEnded = true;
        }
        drain(true);
        if (!muxerStarted || videoTrack < 0) {
            throw new IOException("Encoder produced no video track");
        }
        muxer.stop();
        muxerStarted = false;
        finished = true;
        release();
        return outputFile;
    }

    private void drain(boolean waitForEos) throws IOException {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        boolean eos = false;
        while (!eos) {
            int outputIndex = codec.dequeueOutputBuffer(info, waitForEos ? TIMEOUT_US : 0);
            if (outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!waitForEos) return;
                continue;
            } else if (outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (muxerStarted) throw new IOException("Encoder output format changed more than once");
                videoTrack = muxer.addTrack(codec.getOutputFormat());
                muxer.start();
                muxerStarted = true;
            } else if (outputIndex >= 0) {
                ByteBuffer output = codec.getOutputBuffer(outputIndex);
                if (output != null && info.size > 0) {
                    if (!muxerStarted) {
                        codec.releaseOutputBuffer(outputIndex, false);
                        throw new IOException("Encoded data arrived before output format");
                    }
                    output.position(info.offset);
                    output.limit(info.offset + info.size);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                        muxer.writeSampleData(videoTrack, output, info);
                    }
                }
                eos = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                codec.releaseOutputBuffer(outputIndex, false);
            }
        }
    }

    private void writeYuv420(Bitmap source, Image image) throws IOException {
        Bitmap frame = source;
        boolean scaled = source.getWidth() != width || source.getHeight() != height;
        if (scaled) frame = Bitmap.createScaledBitmap(source, width, height, true);
        try {
            int[] pixels = new int[width * height];
            frame.getPixels(pixels, 0, width, 0, 0, width, height);
            Image.Plane[] planes = image.getPlanes();
            if (planes.length < 3) throw new IOException("Unexpected YUV input plane layout");
            ByteBuffer y = planes[0].getBuffer();
            ByteBuffer u = planes[1].getBuffer();
            ByteBuffer v = planes[2].getBuffer();
            int yRow = planes[0].getRowStride(), yPixel = planes[0].getPixelStride();
            int uRow = planes[1].getRowStride(), uPixel = planes[1].getPixelStride();
            int vRow = planes[2].getRowStride(), vPixel = planes[2].getPixelStride();

            for (int row = 0; row < height; row++) {
                for (int col = 0; col < width; col++) {
                    int rgb = pixels[row * width + col];
                    int r = (rgb >> 16) & 255, g = (rgb >> 8) & 255, b = rgb & 255;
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
        } finally {
            if (scaled && !frame.isRecycled()) frame.recycle();
        }
    }

    private static int clamp(int value) {
        return Math.max(0, Math.min(255, value));
    }

    private void release() {
        if (codec != null) {
            try { codec.stop(); } catch (RuntimeException ignored) { }
            try { codec.release(); } catch (RuntimeException ignored) { }
            codec = null;
        }
        if (muxer != null) {
            if (muxerStarted) {
                try { muxer.stop(); } catch (RuntimeException ignored) { }
                muxerStarted = false;
            }
            try { muxer.release(); } catch (RuntimeException ignored) { }
            muxer = null;
        }
    }

    @Override
    public synchronized void close() {
        if (!finished) {
            release();
            if (outputFile.exists()) outputFile.delete();
            finished = true;
        }
    }
}
