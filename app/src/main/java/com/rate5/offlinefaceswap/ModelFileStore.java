package com.rate5.offlinefaceswap;

import android.content.Context;
import android.net.Uri;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Copies explicitly selected model files into app-private storage. No network access. */
public final class ModelFileStore {
    private static final long EMAP_BYTES = 4L * 512L * 512L;

    public enum Kind {
        SWAP_MODEL("reswapper.onnx", 1024L * 1024L * 1024L),
        ARCFACE_MODEL("arcface.onnx", 512L * 1024L * 1024L),
        // Accept either raw float32 or a NumPy .npy container for the 512x512 matrix.
        EMAP_MATRIX("emap.bin", 16L * 1024L * 1024L);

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

        try {
            if (kind == Kind.EMAP_MATRIX) normalizeEmap(temporary, destination);
            else Files.move(temporary.toPath(), destination.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } catch (Exception error) {
            temporary.delete();
            throw error;
        }
        temporary.delete();
        return destination;
    }

    /**
     * Converts a C-order little-endian NumPy float32 array (512,512) to the
     * raw little-endian float32 format consumed by ArcFaceIdentityModel.
     */
    private static void normalizeEmap(File input, File destination) throws Exception {
        File outputTemp = new File(destination.getParentFile(), destination.getName() + ".normalized");
        long payloadOffset = 0;
        if (input.length() == EMAP_BYTES) {
            payloadOffset = 0; // Already raw float32.
        } else {
            try (RandomAccessFile file = new RandomAccessFile(input, "r")) {
                if (file.length() < 10) throw new IllegalArgumentException("EMAP file is too short.");
                byte[] magic = new byte[6];
                file.readFully(magic);
                byte[] expected = {(byte) 0x93, 'N', 'U', 'M', 'P', 'Y'};
                for (int i = 0; i < expected.length; i++) {
                    if (magic[i] != expected[i]) {
                        throw new IllegalArgumentException("Choose the ReSwapper emap.npy file or a raw float32 EMAP file.");
                    }
                }
                int major = file.readUnsignedByte();
                int minor = file.readUnsignedByte();
                long headerLength;
                if (major == 1) {
                    headerLength = readUnsignedShortLE(file);
                } else if (major == 2 || major == 3) {
                    headerLength = readUnsignedIntLE(file);
                } else {
                    throw new IllegalArgumentException("Unsupported NumPy EMAP version " + major + "." + minor + ".");
                }
                if (headerLength <= 0 || headerLength > 65536 || 10L + headerLength > file.length()) {
                    throw new IllegalArgumentException("Invalid NumPy EMAP header.");
                }
                byte[] headerBytes = new byte[(int) headerLength];
                file.readFully(headerBytes);
                String header = new String(headerBytes, StandardCharsets.US_ASCII);
                if (!header.matches("(?s).*['\"]descr['\"]\\s*:\\s*['\"](?:<f4|=f4|\\|f4)['\"].*")) {
                    throw new IllegalArgumentException("EMAP must use float32 values.");
                }
                if (!header.matches("(?s).*['\"]fortran_order['\"]\\s*:\\s*False.*")) {
                    throw new IllegalArgumentException("EMAP must be stored in standard row-major order.");
                }
                Matcher shape = Pattern.compile("['\"]shape['\"]\\s*:\\s*\\(\\s*512\\s*,\\s*512\\s*\\)").matcher(header);
                if (!shape.find()) throw new IllegalArgumentException("EMAP must have shape 512 x 512.");
                payloadOffset = 8L + (major == 1 ? 2L : 4L) + headerLength;
                if (file.length() - payloadOffset != EMAP_BYTES) {
                    throw new IllegalArgumentException("EMAP payload must contain exactly 512 x 512 float32 values.");
                }
            }
        }

        byte[] matrix = new byte[(int) EMAP_BYTES];
        try (RandomAccessFile file = new RandomAccessFile(input, "r")) {
            file.seek(payloadOffset);
            file.readFully(matrix);
        }
        ByteBuffer values = ByteBuffer.wrap(matrix).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < matrix.length / 4; i++) {
            if (!Float.isFinite(values.getFloat(i * 4))) {
                throw new IllegalArgumentException("EMAP contains invalid non-finite values.");
            }
        }
        try (FileOutputStream output = new FileOutputStream(outputTemp)) {
            output.write(matrix);
            output.getFD().sync();
        }
        try {
            Files.move(outputTemp.toPath(), destination.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } catch (Exception error) {
            outputTemp.delete();
            throw new IllegalStateException("Could not save the normalized EMAP matrix.", error);
        }
    }

    private static int readUnsignedShortLE(RandomAccessFile file) throws Exception {
        int a = file.readUnsignedByte();
        int b = file.readUnsignedByte();
        return a | (b << 8);
    }

    private static long readUnsignedIntLE(RandomAccessFile file) throws Exception {
        long a = file.readUnsignedByte();
        long b = file.readUnsignedByte();
        long c = file.readUnsignedByte();
        long d = file.readUnsignedByte();
        return a | (b << 8) | (c << 16) | (d << 24);
    }

    public static boolean isImported(Context context, Kind kind) {
        File file = getFile(context, kind);
        return file.isFile() && file.length() > 0
                && (kind != Kind.EMAP_MATRIX || file.length() == EMAP_BYTES);
    }
}
