package com.rate5.offlinefaceswap;

import android.content.Context;
import android.content.ContentResolver;
import android.database.Cursor;
import android.net.Uri;
import android.provider.DocumentsContract;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.HashSet;
import java.util.Set;

/** Downloads pinned, hash-verified model assets into app-private storage. */
public final class ModelInstaller {
    public interface ProgressListener {
        void onProgress(String modelName, long downloadedBytes, long totalBytes);
        boolean isCancelled();
        default void onModelReused(String modelName, long verifiedBytes) { }
        default void onModelImported(String modelName, long verifiedBytes) { }
    }

    public static final class ModelSet {
        public final File detector, identity, converter, swapper, landmark68, faceMesh3d;
        private ModelSet(File detector, File identity, File converter, File swapper,
                         File landmark68, File faceMesh3d) {
            this.detector = detector; this.identity = identity; this.converter = converter;
            this.swapper = swapper; this.landmark68 = landmark68; this.faceMesh3d = faceMesh3d;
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
        new Asset("2dfan4.onnx",
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/2dfan4.onnx",
            "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285"),
        // Official Google MediaPipe Face Landmarker float16 v1 bundle (3.76 MB, Apache-2.0).
        new Asset("face_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")
    };

    private ModelInstaller() { }

    public static ModelSet install(Context context, ProgressListener listener) throws IOException {
        if (context == null || listener == null) throw new IllegalArgumentException("Context and listener are required.");
        File directory = OfflineModelRuntime.getModelDirectory(context.getFilesDir());
        for (Asset asset : ASSETS) downloadAndVerify(directory, asset, listener);
        return new ModelSet(new File(directory, ASSETS[0].fileName),
            new File(directory, ASSETS[1].fileName), new File(directory, ASSETS[2].fileName),
            new File(directory, ASSETS[3].fileName), new File(directory, ASSETS[4].fileName),
            new File(directory, ASSETS[5].fileName));
    }

    /**
     * Searches one user-authorized phone folder recursively and imports only
     * exact, SHA-256-verified model files. Android scoped storage requires the
     * user to grant this folder access; the app cannot silently scan all storage.
     */
    public static int importFromTree(Context context, Uri treeUri, ProgressListener listener)
            throws IOException {
        if (context == null || treeUri == null || listener == null) {
            throw new IllegalArgumentException("Context, folder permission, and listener are required.");
        }
        File directory = OfflineModelRuntime.getModelDirectory(context.getFilesDir());
        Set<String> imported = new HashSet<>();
        Set<String> visited = new HashSet<>();
        String rootId = DocumentsContract.getTreeDocumentId(treeUri);
        searchTree(context.getContentResolver(), treeUri, rootId, directory, listener,
                imported, visited, 0);
        return imported.size();
    }

    private static void searchTree(ContentResolver resolver, Uri treeUri, String documentId,
                                   File destinationDirectory, ProgressListener listener,
                                   Set<String> imported, Set<String> visited, int depth)
            throws IOException {
        if (listener.isCancelled()) throw new IOException("Model folder search was cancelled.");
        if (depth > 20 || visited.size() > 10000 || !visited.add(documentId)) return;

        Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, documentId);
        String[] columns = { DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE };
        try (Cursor cursor = resolver.query(childrenUri, columns, null, null, null)) {
            if (cursor == null) return;
            int idColumn = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID);
            int nameColumn = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME);
            int mimeColumn = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_MIME_TYPE);
            while (cursor.moveToNext()) {
                if (listener.isCancelled()) throw new IOException("Model folder search was cancelled.");
                String childId = cursor.getString(idColumn);
                String name = cursor.getString(nameColumn);
                String mime = cursor.getString(mimeColumn);
                if (name == null || childId == null) continue;
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    searchTree(resolver, treeUri, childId, destinationDirectory, listener,
                            imported, visited, depth + 1);
                } else {
                    for (Asset asset : ASSETS) {
                        if (asset.fileName.equals(name) && !imported.contains(name)) {
                            Uri fileUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, childId);
                            File destination = new File(destinationDirectory, asset.fileName);
                            File partial = new File(destinationDirectory, asset.fileName + ".import");
                            try (InputStream input = resolver.openInputStream(fileUri);
                                 FileOutputStream output = new FileOutputStream(partial, false)) {
                                if (input == null) throw new IOException("Cannot read " + name);
                                byte[] buffer = new byte[BUFFER_SIZE];
                                int count;
                                while ((count = input.read(buffer)) != -1) {
                                    if (listener.isCancelled()) throw new IOException("Model import was cancelled.");
                                    output.write(buffer, 0, count);
                                }
                                output.getFD().sync();
                            } catch (IOException error) {
                                if (partial.exists()) partial.delete();
                                throw error;
                            }
                            try {
                                ModelFileVerifier.verifySha256(partial, asset.sha256);
                                if (destination.exists() && !destination.delete()) {
                                    throw new IOException("Could not replace existing " + name);
                                }
                                if (!partial.renameTo(destination)) throw new IOException("Could not finalize " + name);
                                imported.add(name);
                                listener.onModelImported(name, destination.length());
                            } catch (IOException invalid) {
                                if (partial.exists()) partial.delete();
                                // Ignore a same-named file that is not the approved model.
                            }
                        }
                    }
                }
            }
        } catch (SecurityException denied) {
            throw new IOException("Folder access was denied. Please select the model folder again.", denied);
        }
    }

    public static long getApproximateDownloadBytes() {
        return 813L * 1024L * 1024L;
    }

    private static void downloadAndVerify(File directory, Asset asset, ProgressListener listener)
            throws IOException {
        File destination = new File(directory, asset.fileName);
        if (destination.isFile() && destination.length() > 0) {
            try {
                ModelFileVerifier.verifySha256(destination, asset.sha256);
                listener.onModelReused(asset.fileName, destination.length());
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
            if (status != HttpURLConnection.HTTP_OK) throw new IOException("Model server returned HTTP " + status + " for " + asset.fileName);
            long total = connection.getContentLengthLong(), downloaded = 0;
            byte[] buffer = new byte[BUFFER_SIZE];
            try (InputStream input = connection.getInputStream();
                 FileOutputStream output = new FileOutputStream(partial, false)) {
                int count;
                while ((count = input.read(buffer)) != -1) {
                    if (listener.isCancelled()) throw new IOException("Model download was cancelled.");
                    output.write(buffer, 0, count); downloaded += count;
                    listener.onProgress(asset.fileName, downloaded, total);
                }
                output.getFD().sync();
            }
            if (partial.length() <= 0) throw new IOException("Downloaded model is empty: " + asset.fileName);
            ModelFileVerifier.verifySha256(partial, asset.sha256);
            if (destination.exists() && !destination.delete()) throw new IOException("Could not replace model file: " + asset.fileName);
            if (!partial.renameTo(destination)) throw new IOException("Could not finalize model file: " + asset.fileName);
        } finally {
            if (connection != null) connection.disconnect();
            if (partial.exists()) { //noinspection ResultOfMethodCallIgnored
                partial.delete();
            }
        }
    }

    private static final class Asset {
        final String fileName, url, sha256;
        Asset(String fileName, String url, String sha256) {
            this.fileName = fileName; this.url = url; this.sha256 = sha256;
        }
    }
}
