package com.rate5.offlinefaceswap;

import android.content.Context;
import android.net.Uri;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

/** Copies explicitly selected model files into app-private storage. No network access. */
public final class ModelFileStore {
    public enum Kind {
        SWAP_MODEL("reswapper.onnx", 1024L * 1024L * 1024L),
        ARCFACE_MODEL("arcface.onnx", 512L * 1024L * 1024L),
        EMAP_MATRIX("emap.bin", 4L * 512L * 512L);

        final String fileName;
        final long maxBytes;
        Kind(String fileName, long maxBytes) {
            this.fileName = fileName;
            this.maxBytes = maxBytes;
        }
    }

    private ModelFileStore() { }

    public static File getFile(Context context, Kind kind) {
        return new File(new File(context.getFilesDir(), "models"), kind.fileName);
    }

    public static synchronized File importFile(Context context, Uri uri, Kind kind) throws Exception {
        if (context == null || uri == null || kind == null) {
            throw new IllegalArgumentException("A selected model file is required.");
        }
        File directory = new File(context.getFilesDir(), "models");
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IllegalStateException("Could not create private model storage.");
        }
        File destination = getFile(context, kind);
        File temporary = new File(directory, kind.fileName + ".importing");
        long total = 0;
        byte[] buffer = new byte[1024 * 1024];
        try (InputStream input = context.getContentResolver().openInputStream(uri);
             FileOutputStream output = new FileOutputStream(temporary)) {
            if (input == null) throw new IllegalStateException("Cannot read the selected model file.");
            int count;
            while ((count = input.read(buffer)) != -1) {
                total += count;
                if (total > kind.maxBytes) {
                    throw new IllegalArgumentException("Selected model file is larger than the allowed size.");
                }
                output.write(buffer, 0, count);
            }
            output.getFD().sync();
        } catch (Exception error) {
            temporary.delete();
            throw error;
        }
        if (total == 0) {
            temporary.delete();
            throw new IllegalArgumentException("The selected model file is empty.");
        }
        if (kind == Kind.EMAP_MATRIX && total != kind.maxBytes) {
            temporary.delete();
            throw new IllegalArgumentException("EMAP must be exactly 1,048,576 bytes (512 x 512 float32).");
        }
        try {
            Files.move(temporary.toPath(), destination.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } catch (Exception error) {
            temporary.delete();
            throw new IllegalStateException("Could not save the model in private app storage.", error);
        }
        return destination;
    }

    public static boolean isImported(Context context, Kind kind) {
        File file = getFile(context, kind);
        return file.isFile() && file.length() > 0
                && (kind != Kind.EMAP_MATRIX || file.length() == kind.maxBytes);
    }
}
