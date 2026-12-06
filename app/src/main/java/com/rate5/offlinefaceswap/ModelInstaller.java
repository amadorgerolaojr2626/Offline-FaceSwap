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
import java.util.HashSet;
import java.util.Set;

/** Imports user-selected, hash-verified model assets into app-private storage. No network downloads. */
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

    private static final int BUFFER_SIZE = 256 * 1024;

    private static final Asset[] ASSETS = {
        new Asset("face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
        new Asset("arcface_w600k_r50.onnx", "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1"),
        new Asset("crossface_ghost.onnx", "9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957"),
        new Asset("ghost_1_256.onnx", "4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924"),
        new Asset("2dfan4.onnx", "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285"),
        new Asset("face_landmarker.task", "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")
    };

    private ModelInstaller() { }

    public static ModelSet install(Context context, ProgressListener listener) throws IOException {
        if (context == null || listener == null) throw new IllegalArgumentException("Context and listener are required.");
        File directory = OfflineModelRuntime.getModelDirectory(context.getFilesDir());
        StringBuilder missing = new StringBuilder();
        StringBuilder mismatched = new StringBuilder();
        for (Asset asset : ASSETS) {
            File model = new File(directory, asset.fileName);
            if (!model.isFile() || model.length() <= 0) {
                appendName(missing, asset.fileName);
                continue;
            }
            String actual = ModelFileVerifier.sha256(model);
            if (!asset.sha256.equalsIgnoreCase(actual)) {
                appendName(mismatched, asset.fileName + " (actual SHA-256: " + actual + ")");
                continue;
            }
            listener.onModelReused(asset.fileName, model.length());
        }
        if (missing.length() > 0 || mismatched.length() > 0) {
            StringBuilder message = new StringBuilder("Model check failed.");
            if (missing.length() > 0) message.append(" MISSING: ").append(missing).append(".");
            if (mismatched.length() > 0) message.append(" HASH MISMATCH: ").append(mismatched).append(".");
            message.append(" Select the folder containing the exact approved model files. The app will not download models.");
            throw new IOException(message.toString());
        }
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
        Set<String> mismatched = new HashSet<>();
        Set<String> visited = new HashSet<>();
        String rootId = DocumentsContract.getTreeDocumentId(treeUri);
        searchTree(context.getContentResolver(), treeUri, rootId, directory, listener,
                imported, mismatched, visited, 0);
        if (!mismatched.isEmpty()) {
            throw new IOException("These files were FOUND but rejected because their contents do not match the approved model: "
                    + join(mismatched) + ". Keep the files; check that each download is the original model file, not a webpage or Git LFS pointer.");
        }
        return imported.size();
    }

    private static void searchTree(ContentResolver resolver, Uri treeUri, String documentId,
                                   File destinationDirectory, ProgressListener listener,
                                   Set<String> imported, Set<String> mismatched,
                                   Set<String> visited, int depth)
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
                            imported, mismatched, visited, depth + 1);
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
                            String actualHash;
                            try {
                                actualHash = ModelFileVerifier.sha256(partial);
                            } catch (IOException unreadable) {
                                if (partial.exists()) partial.delete();
                                throw new IOException("FOUND but UNREADABLE: " + name + " (" + unreadable.getMessage() + ")", unreadable);
                            }
                            if (!asset.sha256.equalsIgnoreCase(actualHash)) {
                                if (partial.exists()) partial.delete();
                                mismatched.add(name + " [actual SHA-256 " + actualHash + "]");
                                continue;
                            }
                            // A selected folder may contain duplicate filenames in different
                            // subfolders. If an earlier duplicate was invalid but this copy is
                            // valid, the valid model wins and clears the earlier mismatch.
                            mismatched.removeIf(value -> value.startsWith(name + " [actual SHA-256 "));
                            if (destination.exists() && !destination.delete()) {
                                if (partial.exists()) partial.delete();
                                throw new IOException("Could not replace existing " + name);
                            }
                            if (!partial.renameTo(destination)) throw new IOException("Could not finalize " + name);
                            imported.add(name);
                            listener.onModelImported(name, destination.length());
                        }
                    }
                }
            }
        } catch (SecurityException denied) {
            throw new IOException("Folder access was denied. Please select the model folder again.", denied);
        }
    }

    private static void appendName(StringBuilder builder, String value) {
        if (builder.length() > 0) builder.append(", ");
        builder.append(value);
    }

    private static String join(Set<String> values) {
        StringBuilder result = new StringBuilder();
        for (String value : values) appendName(result, value);
        return result.toString();
    }

    private static final class Asset {
        final String fileName, sha256;
        Asset(String fileName, String sha256) {
            this.fileName = fileName; this.sha256 = sha256;
        }
    }
}
