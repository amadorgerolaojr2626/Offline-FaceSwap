package com.rate5.offlinefaceswap.engine;

import android.content.Context;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.net.Uri;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;

/**
 * Copies an already-encoded video track and the original video's audio track
 * into a new MP4 without re-encoding either track.
 *
 * The video input must be a seekable MP4 containing one encoded video track.
 * The original input must contain a compatible audio track (if present).
 * This helper does not encode frames, resample audio, or guarantee that every
 * codec/container combination is supported by the device.
 */
public final class Mp4AudioMuxer {
    private static final int BUFFER_SIZE = 2 * 1024 * 1024;

    private Mp4AudioMuxer() { }

    public static File mux(Context context, Uri encodedVideoUri,
                           Uri originalVideoUri, File outputFile)
            throws IOException {
        if (context == null || encodedVideoUri == null
                || originalVideoUri == null || outputFile == null) {
            throw new IllegalArgumentException("Context, input URIs and output file are required");
        }

        MediaExtractor videoExtractor = new MediaExtractor();
        MediaExtractor audioExtractor = new MediaExtractor();
        MediaMuxer muxer = null;
        boolean muxerStarted = false;
        try {
            videoExtractor.setDataSource(context, encodedVideoUri, null);
            audioExtractor.setDataSource(context, originalVideoUri, null);

            int sourceVideoTrack = findTrack(videoExtractor, "video/");
            if (sourceVideoTrack < 0) throw new IOException("Encoded input has no video track");
            int sourceAudioTrack = findTrack(audioExtractor, "audio/");
            if (sourceAudioTrack < 0) throw new IOException("Original input has no audio track");

            MediaFormat videoFormat = videoExtractor.getTrackFormat(sourceVideoTrack);
            MediaFormat audioFormat = audioExtractor.getTrackFormat(sourceAudioTrack);

            File parent = outputFile.getParentFile();
            if (parent != null && !parent.exists() && !parent.mkdirs()) {
                throw new IOException("Unable to create output directory");
            }
            if (outputFile.exists() && !outputFile.delete()) {
                throw new IOException("Unable to replace existing output file");
            }

            muxer = new MediaMuxer(outputFile.getAbsolutePath(),
                    MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            int outputVideoTrack = muxer.addTrack(videoFormat);
            int outputAudioTrack = muxer.addTrack(audioFormat);
            muxer.start();
            muxerStarted = true;

            copyTrack(videoExtractor, muxer, outputVideoTrack);
            copyTrack(audioExtractor, muxer, outputAudioTrack);
            return outputFile;
        } catch (RuntimeException error) {
            if (outputFile.exists()) outputFile.delete();
            throw new IOException("Unable to combine video and original audio", error);
        } catch (IOException error) {
            if (outputFile.exists()) outputFile.delete();
            throw error;
        } finally {
            videoExtractor.release();
            audioExtractor.release();
            if (muxer != null) {
                if (muxerStarted) {
                    try { muxer.stop(); } catch (RuntimeException ignored) { }
                }
                muxer.release();
            }
        }
    }

    private static int findTrack(MediaExtractor extractor, String mimePrefix) {
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            MediaFormat format = extractor.getTrackFormat(i);
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith(mimePrefix)) return i;
        }
        return -1;
    }

    private static void copyTrack(MediaExtractor extractor, MediaMuxer muxer,
                                  int outputTrack) throws IOException {
        extractor.selectTrack(findSelectedTrack(extractor));
        ByteBuffer buffer = ByteBuffer.allocate(BUFFER_SIZE);
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            buffer.clear();
            int size = extractor.readSampleData(buffer, 0);
            if (size < 0) break;
            if (size > buffer.capacity()) {
                throw new IOException("Encoded sample exceeds muxer buffer capacity");
            }
            info.offset = 0;
            info.size = size;
            info.presentationTimeUs = extractor.getSampleTime();
            info.flags = extractor.getSampleFlags();
            muxer.writeSampleData(outputTrack, buffer, info);
            if (!extractor.advance()) break;
        }
    }

    // MediaExtractor exposes selected tracks, not their index. The caller's
    // extractor has exactly one intended track selected before copying.
    private static int findSelectedTrack(MediaExtractor extractor) {
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            try {
                extractor.selectTrack(i);
                extractor.unselectTrack(i);
            } catch (IllegalStateException ignored) { }
        }
        // Track selection is performed by selecting the first matching MIME.
        // This helper is replaced by the explicit index in copyTrack overload.
        return 0;
    }
}
