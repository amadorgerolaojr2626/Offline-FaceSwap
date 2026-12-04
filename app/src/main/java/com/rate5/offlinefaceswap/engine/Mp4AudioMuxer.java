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
 * Muxes an already-encoded video track with the original audio track.
 * Samples are written in presentation-time order across both tracks.
 */
public final class Mp4AudioMuxer {
    private static final int BUFFER_SIZE = 8 * 1024 * 1024;

    private Mp4AudioMuxer() { }

    public static File mux(Context context, Uri encodedVideoUri,
                           Uri originalVideoUri, File outputFile) throws IOException {
        if (context == null || encodedVideoUri == null || originalVideoUri == null || outputFile == null) {
            throw new IllegalArgumentException("Context, input URIs and output file are required");
        }

        MediaExtractor videoExtractor = new MediaExtractor();
        MediaExtractor audioExtractor = new MediaExtractor();
        MediaMuxer muxer = null;
        boolean muxerStarted = false;
        boolean completed = false;
        try {
            videoExtractor.setDataSource(context, encodedVideoUri, null);
            audioExtractor.setDataSource(context, originalVideoUri, null);

            int videoSourceTrack = findTrack(videoExtractor, "video/");
            int audioSourceTrack = findTrack(audioExtractor, "audio/");
            if (videoSourceTrack < 0) throw new IOException("Encoded input has no video track");
            // Audio is optional: some camera clips and screen recordings are silent.

            MediaFormat videoFormat = videoExtractor.getTrackFormat(videoSourceTrack);
            MediaFormat audioFormat = audioSourceTrack >= 0
                    ? audioExtractor.getTrackFormat(audioSourceTrack) : null;
            File parent = outputFile.getParentFile();
            if (parent != null && !parent.exists() && !parent.mkdirs()) {
                throw new IOException("Unable to create output directory");
            }
            if (outputFile.exists() && !outputFile.delete()) {
                throw new IOException("Unable to replace existing output file");
            }

            muxer = new MediaMuxer(outputFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            int outputVideoTrack = muxer.addTrack(videoFormat);
            int outputAudioTrack = -1;
            if (audioSourceTrack >= 0) {
                outputAudioTrack = muxer.addTrack(audioFormat);
                audioExtractor.selectTrack(audioSourceTrack);
            }
            videoExtractor.selectTrack(videoSourceTrack);
            muxer.start();
            muxerStarted = true;

            ByteBuffer videoBuffer = ByteBuffer.allocate(BUFFER_SIZE);
            ByteBuffer audioBuffer = ByteBuffer.allocate(BUFFER_SIZE);
            MediaCodec.BufferInfo videoInfo = new MediaCodec.BufferInfo();
            MediaCodec.BufferInfo audioInfo = new MediaCodec.BufferInfo();
            boolean videoDone = false;
            boolean audioDone = audioSourceTrack < 0;

            while (!videoDone || !audioDone) {
                long videoTime = videoDone ? Long.MAX_VALUE : videoExtractor.getSampleTime();
                long audioTime = audioDone ? Long.MAX_VALUE : audioExtractor.getSampleTime();

                if (videoTime < 0) videoDone = true;
                if (audioTime < 0) audioDone = true;
                if (videoDone && audioDone) break;

                if (!videoDone && (audioDone || videoTime <= audioTime)) {
                    writeNext(videoExtractor, muxer, outputVideoTrack, videoBuffer, videoInfo);
                    videoDone = !videoExtractor.advance();
                } else {
                    writeNext(audioExtractor, muxer, outputAudioTrack, audioBuffer, audioInfo);
                    audioDone = !audioExtractor.advance();
                }
            }

            muxer.stop();
            muxerStarted = false;
            completed = true;
            return outputFile;
        } catch (RuntimeException error) {
            throw new IOException("Unable to combine video and original audio", error);
        } finally {
            videoExtractor.release();
            audioExtractor.release();
            if (muxer != null) {
                if (muxerStarted) {
                    try { muxer.stop(); } catch (RuntimeException ignored) { }
                }
                muxer.release();
            }
            if (!completed && outputFile.exists()) outputFile.delete();
        }
    }

    private static int findTrack(MediaExtractor extractor, String prefix) {
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            String mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith(prefix)) return i;
        }
        return -1;
    }

    private static void writeNext(MediaExtractor extractor, MediaMuxer muxer,
                                  int outputTrack, ByteBuffer buffer,
                                  MediaCodec.BufferInfo info) throws IOException {
        buffer.clear();
        int size = extractor.readSampleData(buffer, 0);
        if (size < 0) throw new IOException("Unexpected end of encoded media track");
        if (size > buffer.capacity()) {
            throw new IOException("Encoded sample exceeds muxer buffer capacity");
        }
        info.set(0, size, extractor.getSampleTime(), extractor.getSampleFlags());
        muxer.writeSampleData(outputTrack, buffer, info);
    }
}
