package com.rate5.offlinefaceswap;

import android.content.Context;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * Downloads pinned ONNX assets once into app-private storage.
 * Call from a worker thread. Media is never uploaded; this is model-only setup.
 */
public final class ModelInstaller {
    public interface ProgressListener {
        void onProgress(String modelName, long downloadedBytes, long totalBytes);
        boolean isCancelled();
    }

    public static final class ModelSet {
        public final File detector;
        public final File identity;
        public final File converter;
        public final File swapper;
        public final File landmark68;

        private ModelSet(File detector, File identity, File converter, File swapper,
                         File landmark68) {
            this.detector = detector;
            this.identity = identity;
            this.converter = converter;
            this.swapper = swapper;
            this.landmark68 = landmark68;
        }
    }

    private static final int CONNECT_TIMEOUT_MS = 20000;
    private static final int READ_TIMEOUT_MS = 60000;
    private static final int BUFFER_SIZE = 256 * 1024;

    private static final Asset[] ASSETS = {
            new Asset("face_detection_yunet_2023mar.onnx",
                    "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
            new Asset("arcface_w600k_r50.onnx",
                    "https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/arcface_w600k_r50.onnx",
                    "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1"),
            new Asset("crossface_ghost.onnx",
                    "https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_ghost.onnx",
                    "9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957"),
            new Asset("ghost_1_256.onnx",
                    "https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/ghost_1_256.onnx",
                    "4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924"),
            // FaceFusion 2DFAN4: 68-point face landmarks, MIT-licensed model.
            new Asset("2dfan4.onnx",
                    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/2dfan4.onnx",
                    "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285")
    };

    private ModelInstaller() { }

    public static ModelSet install(Context context, ProgressListener listener) throws IOException {
        if (context == null || listener == null) throw new IllegalArgumentException("Context and listener are required.");
        File directory = OfflineModelRuntime.getModelDirectory(context.getFilesDir());
        for (Asset asset : ASSETS) downloadAndVerify(directory, asset, listener);
        return new ModelSet(
                new File(directory, ASSETS[0].fileName),
                new File(directory, ASSETS[1].fileName),
                new File(directory, ASSETS[2].fileName),
                new File(directory, ASSETS[3].fileName),
                new File(directory, ASSETS[4].fileName));
    }

    public static long getApproximateDownloadBytes() {
        return 809L * 1024L * 1024L;
    }

    private static void downloadAndVerify(File directory, Asset asset, ProgressListener listener)
            throws IOException {
        File destination = new File(directory, asset.fileName);
        if (destination.isFile() && destination.length() > 0) {
            try {
                ModelFileVerifier.verifySha256(destination, asset.sha256);
                listener.onProgress(asset.fileName, destination.length(), destination.length());
                return;
            } catch (IOException invalid) {
                if (!destination.delete()) throw new IOException("Could not remove corrupted model: " + asset.fileName);
            }
        }

        File partial = new File(directory, asset.fileName + ".part");
        HttpURLConnection connection = null;
        try {
            if (listener.isCancelled()) throw new IOException("Model download was cancelled.");
            connection = (HttpURLConnection) new URL(asset.url).openConnection();
            connection.setConnectTimeout(CONNECT_TIMEOUT_MS);
            connection.setReadTimeout(READ_TIMEOUT_MS);
            connection.setInstanceFollowRedirects(true);
            connection.setRequestProperty("User-Agent", "Rate5-OfflineFaceSwap/1.0");
            int status = connection.getResponseCode();
            if (status != HttpURLConnection.HTTP_OK) {
                throw new IOException("Model server returned HTTP " + status + " for " + asset.fileName);
            }
            long total = connection.getContentLengthLong();
            long downloaded = 0;
            byte[] buffer = new byte[BUFFER_SIZE];
            try (InputStream input = connection.getInputStream();
                 FileOutputStream output = new FileOutputStream(partial, false)) {
                int count;
                while ((count = input.read(buffer)) != -1) {
                    if (listener.isCancelled()) throw new IOException("Model download was cancelled.");
                    output.write(buffer, 0, count);
                    downloaded += count;
                    listener.onProgress(asset.fileName, downloaded, total);
                }
                output.getFD().sync();
            }
            if (partial.length() <= 0) throw new IOException("Downloaded model is empty: " + asset.fileName);
            ModelFileVerifier.verifySha256(partial, asset.sha256);
            if (destination.exists() && !destination.delete()) {
                throw new IOException("Could not replace model file: " + asset.fileName);
            }
            if (!partial.renameTo(destination)) {
                throw new IOException("Could not finalize model file: " + asset.fileName);
            }
        } finally {
            if (connection != null) connection.disconnect();
            if (partial.exists()) {
                //noinspection ResultOfMethodCallIgnored
                partial.delete();
            }
        }
    }

    private static final class Asset {
        final String fileName;
        final String url;
        final String sha256;

        Asset(String fileName, String url, String sha256) {
            this.fileName = fileName;
            this.url = url;
            this.sha256 = sha256;
        }
    }
}
