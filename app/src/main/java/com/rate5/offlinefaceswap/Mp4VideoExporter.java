package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaCodecList;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.net.Uri;
import android.view.Surface;

import java.io.File;
import java.nio.ByteBuffer;

/**
 * Encodes processed RGB frames to H.264 MP4 and copies the source audio track
 * into the same container. All work is local to the device.
 */
public final class Mp4VideoExporter implements AutoCloseable {
    private static final String MIME = "video/avc";
    private static final int TIMEOUT_US = 10_000;
    private final Context context;
    private final Uri sourceVideo;
    private final File outputFile;
    private MediaCodec encoder;
    private MediaMuxer muxer;
    private MediaExtractor audioExtractor;
    private int videoTrack = -1;
    private int audioTrack = -1;
    private int muxerAudioTrack = -1;
    private boolean muxerStarted;
    private boolean encoderStarted;
    private boolean inputEnded;
    private int width;
    private int height;
    private int colorFormat;
    private MediaCodecInfo selectedEncoderInfo;

    public Mp4VideoExporter(Context context, Uri sourceVideo, File outputFile) {
        this.context = context.getApplicationContext();
        this.sourceVideo = sourceVideo;
        this.outputFile = outputFile;
    }

    public void writeFrame(Bitmap bitmap, long presentationTimeUs) throws Exception {
        if (bitmap == null || bitmap.isRecycled()) throw new IllegalArgumentException("Invalid video frame.");
        if (encoder == null) startEncoder(bitmap.getWidth(), bitmap.getHeight());
        int inputIndex = encoder.dequeueInputBuffer(TIMEOUT_US);
        while (inputIndex < 0) {
            drainEncoder(false);
            inputIndex = encoder.dequeueInputBuffer(TIMEOUT_US);
        }
        if (colorFormat == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible) {
            android.media.Image image = encoder.getInputImage(inputIndex);
            if (image == null) throw new IllegalStateException("The video encoder did not provide an input image.");
            try { writeFlexibleYuv(bitmap, image); } finally { image.close(); }
        } else {
            ByteBuffer input = encoder.getInputBuffer(inputIndex);
            if (input == null) throw new IllegalStateException("The video encoder input buffer is unavailable.");
            input.clear();
            writePackedYuv(bitmap, input, colorFormat);
        }
        encoder.queueInputBuffer(inputIndex, 0, width * height * 3 / 2,
                Math.max(0, presentationTimeUs), 0);
        drainEncoder(false);
    }

    private void startEncoder(int frameWidth, int frameHeight) throws Exception {
        width = frameWidth & ~1;
        height = frameHeight & ~1;
        if (width < 2 || height < 2) throw new IllegalArgumentException("Video dimensions are too small.");
        MediaCodecInfo.CodecCapabilities caps = findEncoderCapabilities();
        if (caps == null) throw new IllegalStateException("This device has no compatible H.264 video encoder.");
        colorFormat = chooseColorFormat(caps);
        MediaFormat format = MediaFormat.createVideoFormat(MIME, width, height);
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, colorFormat);
        format.setInteger(MediaFormat.KEY_BIT_RATE, Math.min(12_000_000, Math.max(1_500_000, width * height * 4)));
        format.setInteger(MediaFormat.KEY_FRAME_RATE, 15);
        format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2);
        encoder = MediaCodec.createByCodecName(selectedEncoderInfo.getName());
        encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        encoder.start();
        encoderStarted = true;
        prepareAudioExtractor();
    }

    private MediaCodecInfo.CodecCapabilities findEncoderCapabilities() {
        MediaCodecList list = new MediaCodecList(MediaCodecList.REGULAR_CODECS);
        for (MediaCodecInfo info : list.getCodecInfos()) {
            if (!info.isEncoder()) continue;
            for (String type : info.getSupportedTypes()) {
                if (MIME.equalsIgnoreCase(type)) {
                    try {
                        MediaCodecInfo.CodecCapabilities capabilities = info.getCapabilitiesForType(type);
                        selectedEncoderInfo = info;
                        return capabilities;
                    } catch (Exception ignored) { }
                }
            }
        }
        return null;
    }

    private int chooseColorFormat(MediaCodecInfo.CodecCapabilities caps) {
        int[] preferred = {
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar
        };
        for (int candidate : preferred) {
            for (int supported : caps.colorFormats) if (supported == candidate) return candidate;
        }
        throw new IllegalStateException("The available H.264 encoder does not support a compatible YUV420 input format.");
    }

    private void prepareAudioExtractor() {
        try {
            audioExtractor = new MediaExtractor();
            audioExtractor.setDataSource(context, sourceVideo, null);
            for (int i = 0; i < audioExtractor.getTrackCount(); i++) {
                MediaFormat trackFormat = audioExtractor.getTrackFormat(i);
                String mime = trackFormat.getString(MediaFormat.KEY_MIME);
                if (mime != null && mime.startsWith("audio/")) {
                    audioExtractor.selectTrack(i);
                    audioTrack = i;
                    return;
                }
            }
            audioExtractor.release();
            audioExtractor = null;
        } catch (Exception ignored) {
            if (audioExtractor != null) {
                try { audioExtractor.release(); } catch (Exception ignoredAgain) { }
                audioExtractor = null;
            }
        }
    }

    private void writeFlexibleYuv(Bitmap bitmap, android.media.Image image) {
        Bitmap scaled = bitmap.getWidth() == width && bitmap.getHeight() == height
                ? bitmap : Bitmap.createScaledBitmap(bitmap, width, height, true);
        int[] pixels = new int[width * height];
        scaled.getPixels(pixels, 0, width, 0, 0, width, height);
        android.media.Image.Plane[] planes = image.getPlanes();
        ByteBuffer y = planes[0].getBuffer(), u = planes[1].getBuffer(), v = planes[2].getBuffer();
        int ys = planes[0].getRowStride(), yp = planes[0].getPixelStride();
        int us = planes[1].getRowStride(), up = planes[1].getPixelStride();
        int vs = planes[2].getRowStride(), vp = planes[2].getPixelStride();
        for (int row = 0; row < height; row++) for (int col = 0; col < width; col++) {
            int c = pixels[row * width + col];
            int r = (c >> 16) & 255, g = (c >> 8) & 255, b = c & 255;
            put(y, row * ys + col * yp, clamp(((66*r + 129*g + 25*b + 128) >> 8) + 16));
            if ((row & 1) == 0 && (col & 1) == 0) {
                int yy = row / 2, xx = col / 2;
                put(u, yy * us + xx * up, clamp(((-38*r - 74*g + 112*b + 128) >> 8) + 128));
                put(v, yy * vs + xx * vp, clamp(((112*r - 94*g - 18*b + 128) >> 8) + 128));
            }
        }
        if (scaled != bitmap) scaled.recycle();
    }

    private void writePackedYuv(Bitmap bitmap, ByteBuffer out, int format) {
        Bitmap scaled = bitmap.getWidth() == width && bitmap.getHeight() == height
                ? bitmap : Bitmap.createScaledBitmap(bitmap, width, height, true);
        int[] pixels = new int[width * height];
        scaled.getPixels(pixels, 0, width, 0, 0, width, height);
        byte[] yPlane = new byte[width * height];
        byte[] uPlane = new byte[width * height / 4];
        byte[] vPlane = new byte[width * height / 4];
        for (int row = 0; row < height; row++) for (int col = 0; col < width; col++) {
            int c = pixels[row * width + col];
            int r = (c >> 16) & 255, g = (c >> 8) & 255, b = c & 255;
            yPlane[row * width + col] = (byte) clamp(((66*r + 129*g + 25*b + 128) >> 8) + 16);
            if ((row & 1) == 0 && (col & 1) == 0) {
                int i = (row / 2) * (width / 2) + col / 2;
                uPlane[i] = (byte) clamp(((-38*r - 74*g + 112*b + 128) >> 8) + 128);
                vPlane[i] = (byte) clamp(((112*r - 94*g - 18*b + 128) >> 8) + 128);
            }
        }
        out.put(yPlane);
        if (format == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar) {
            out.put(uPlane); out.put(vPlane);
        } else {
            for (int i = 0; i < uPlane.length; i++) { out.put(uPlane[i]); out.put(vPlane[i]); }
        }
        if (scaled != bitmap) scaled.recycle();
    }

    private static void put(ByteBuffer buffer, int index, int value) {
        if (index >= 0 && index < buffer.capacity()) buffer.put(index, (byte) value);
    }
    private static int clamp(int value) { return Math.max(0, Math.min(255, value)); }

    private void drainEncoder(boolean endOfStream) throws Exception {
        if (endOfStream && !inputEnded) {
            int index = encoder.dequeueInputBuffer(TIMEOUT_US);
            while (index < 0) {
                drainEncoder(false);
                index = encoder.dequeueInputBuffer(TIMEOUT_US);
            }
            encoder.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            inputEnded = true;
        }
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            int outputIndex = encoder.dequeueOutputBuffer(info, endOfStream ? TIMEOUT_US : 0);
            if (outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!endOfStream) break;
                continue;
            }
            if (outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (muxer != null) throw new IllegalStateException("Encoder output format changed more than once.");
                muxer = new MediaMuxer(outputFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
                videoTrack = muxer.addTrack(encoder.getOutputFormat());
                if (audioExtractor != null && audioTrack >= 0) {
                    muxerAudioTrack = muxer.addTrack(audioExtractor.getTrackFormat(audioTrack));
                }
                muxer.start();
                muxerStarted = true;
                continue;
            }
            if (outputIndex < 0) continue;
            ByteBuffer encoded = encoder.getOutputBuffer(outputIndex);
            if (encoded != null && info.size > 0 && muxerStarted
                    && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                encoded.position(info.offset);
                encoded.limit(info.offset + info.size);
                muxer.writeSampleData(videoTrack, encoded, info);
            }
            boolean finished = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
            encoder.releaseOutputBuffer(outputIndex, false);
            if (finished) break;
        }
    }

    public void finish() throws Exception {
        if (encoder == null) throw new IllegalStateException("No video frames were supplied for export.");
        drainEncoder(true);
        if (!muxerStarted) throw new IllegalStateException("The H.264 encoder produced no output.");
        copyAudio();
    }

    private void copyAudio() throws Exception {
        if (audioExtractor == null || muxerAudioTrack < 0) return;
        int max = 1024 * 1024;
        ByteBuffer buffer = ByteBuffer.allocate(max);
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            buffer.clear();
            int size = audioExtractor.readSampleData(buffer, 0);
            if (size < 0) break;
            info.offset = 0;
            info.size = size;
            info.presentationTimeUs = audioExtractor.getSampleTime();
            info.flags = audioExtractor.getSampleFlags();
            muxer.writeSampleData(muxerAudioTrack, buffer, info);
            audioExtractor.advance();
        }
    }

    @Override
    public void close() {
        if (encoder != null) {
            try { if (encoderStarted) encoder.stop(); } catch (Exception ignored) { }
            try { encoder.release(); } catch (Exception ignored) { }
            encoder = null;
        }
        if (audioExtractor != null) {
            try { audioExtractor.release(); } catch (Exception ignored) { }
            audioExtractor = null;
        }
        if (muxer != null) {
            try { if (muxerStarted) muxer.stop(); } catch (Exception ignored) { }
            try { muxer.release(); } catch (Exception ignored) { }
            muxer = null;
        }
    }
}
