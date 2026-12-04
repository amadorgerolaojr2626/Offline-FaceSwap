package com.rate5.offlinefaceswap;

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
 * Remuxes the original AAC audio track with a newly encoded silent MP4 video.
 * No audio re-encoding is performed; source audio samples are copied as-is.
 * The temporary video and final output must be different files.
 */
public final class Mp4AudioRemuxer {
    private static final int MAX_SAMPLE_BUFFER = 8 * 1024 * 1024;

    private Mp4AudioRemuxer() { }

    public static File combine(Context context, File silentVideo, Uri originalVideo,
                               File finalOutput) throws IOException {
        if (context == null || silentVideo == null || originalVideo == null
                || finalOutput == null || !silentVideo.isFile()
                || silentVideo.length() <= 0
                || silentVideo.getAbsolutePath().equals(finalOutput.getAbsolutePath())) {
            throw new IOException("Valid source, temporary video and final output are required.");
        }

        MediaExtractor videoExtractor = new MediaExtractor();
        MediaExtractor audioExtractor = new MediaExtractor();
        MediaMuxer muxer = null;
        boolean muxerStarted = false;
        try {
            videoExtractor.setDataSource(silentVideo.getAbsolutePath());
            audioExtractor.setDataSource(context, originalVideo, null);

            int videoInputTrack = findTrack(videoExtractor, "video/");
            if (videoInputTrack < 0) throw new IOException("Temporary file has no video track.");
            videoExtractor.selectTrack(videoInputTrack);
            MediaFormat videoFormat = videoExtractor.getTrackFormat(videoInputTrack);

            int audioInputTrack = findTrack(audioExtractor, "audio/");
            MediaFormat audioFormat = null;
            if (audioInputTrack >= 0) {
                audioFormat = audioExtractor.getTrackFormat(audioInputTrack);
                String audioMime = audioFormat.getString(MediaFormat.KEY_MIME);
                if (!"audio/mp4a-latm".equals(audioMime)) {
                    throw new IOException("Original audio is not AAC. Safe audio copying is unavailable for this format.");
                }
                audioExtractor.selectTrack(audioInputTrack);
            }

            muxer = new MediaMuxer(finalOutput.getAbsolutePath(),
                    MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            int videoOutputTrack = muxer.addTrack(videoFormat);
            int audioOutputTrack = audioFormat == null ? -1 : muxer.addTrack(audioFormat);
            muxer.start();
            muxerStarted = true;

            int videoCapacity = bufferCapacity(videoFormat);
            int audioCapacity = audioFormat == null ? 0 : bufferCapacity(audioFormat);
            ByteBuffer videoBuffer = ByteBuffer.allocateDirect(videoCapacity);
            ByteBuffer audioBuffer = audioFormat == null ? null : ByteBuffer.allocateDirect(audioCapacity);
            MediaCodec.BufferInfo videoInfo = new MediaCodec.BufferInfo();
            MediaCodec.BufferInfo audioInfo = new MediaCodec.BufferInfo();

            long nextVideoPts = videoExtractor.getSampleTime();
            long nextAudioPts = audioFormat == null ? -1L : audioExtractor.getSampleTime();
            while (nextVideoPts >= 0 || nextAudioPts >= 0) {
                if (nextAudioPts < 0 || (nextVideoPts >= 0 && nextVideoPts <= nextAudioPts)) {
                    videoBuffer.clear();
                    int size = videoExtractor.readSampleData(videoBuffer, 0);
                    if (size < 0) break;
                    videoInfo.set(0, size, nextVideoPts, videoExtractor.getSampleFlags());
                    videoBuffer.position(0);
                    videoBuffer.limit(size);
                    muxer.writeSampleData(videoOutputTrack, videoBuffer, videoInfo);
                    videoExtractor.advance();
                    nextVideoPts = videoExtractor.getSampleTime();
                } else {
                    audioBuffer.clear();
                    int size = audioExtractor.readSampleData(audioBuffer, 0);
                    if (size < 0) {
                        nextAudioPts = -1L;
                        continue;
                    }
                    audioInfo.set(0, size, nextAudioPts, audioExtractor.getSampleFlags());
                    audioBuffer.position(0);
                    audioBuffer.limit(size);
                    muxer.writeSampleData(audioOutputTrack, audioBuffer, audioInfo);
                    audioExtractor.advance();
                    nextAudioPts = audioExtractor.getSampleTime();
                }
            }
            muxer.stop();
            muxerStarted = false;
            if (!finalOutput.isFile() || finalOutput.length() <= 0) {
                throw new IOException("Final MP4 file was not created.");
            }
            return finalOutput;
        } catch (IOException error) {
            throw error;
        } catch (Exception error) {
            throw new IOException("Could not combine the processed video with original audio.", error);
        } finally {
            if (muxer != null) {
                if (muxerStarted) {
                    try { muxer.stop(); } catch (Exception ignored) { }
                }
                try { muxer.release(); } catch (Exception ignored) { }
            }
            try { videoExtractor.release(); } catch (Exception ignored) { }
            try { audioExtractor.release(); } catch (Exception ignored) { }
        }
    }

    private static int findTrack(MediaExtractor extractor, String prefix) {
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            String mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith(prefix)) return i;
        }
        return -1;
    }

    private static int bufferCapacity(MediaFormat format) throws IOException {
        int size = format.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE)
                ? format.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE) : 1024 * 1024;
        if (size <= 0 || size > MAX_SAMPLE_BUFFER) {
            throw new IOException("Media sample size is outside the supported memory limit.");
        }
        return Math.max(size, 64 * 1024);
    }
}
