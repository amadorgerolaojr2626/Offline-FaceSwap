package com.rate5.offlinefaceswap;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Locale;

/** Utilities for checking downloaded model files against a pinned SHA-256 digest. */
public final class ModelFileVerifier {
    private static final int BUFFER_SIZE = 64 * 1024;

    private ModelFileVerifier() { }

    /** Returns the lowercase hexadecimal SHA-256 digest of a regular file. */
    public static String sha256(File file) throws IOException {
        if (file == null || !file.isFile() || file.length() == 0) {
            throw new IOException("Model file is missing, empty, or not a regular file.");
        }

        final MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 is not available on this Android device.", impossible);
        }

        byte[] buffer = new byte[BUFFER_SIZE];
        try (FileInputStream input = new FileInputStream(file)) {
            int count;
            while ((count = input.read(buffer)) != -1) {
                digest.update(buffer, 0, count);
            }
        }

        StringBuilder hex = new StringBuilder(64);
        for (byte value : digest.digest()) {
            hex.append(String.format(Locale.ROOT, "%02x", value & 0xff));
        }
        return hex.toString();
    }

    /** Throws if the file digest does not match a reviewed 64-character SHA-256. */
    public static void verifySha256(File file, String expectedSha256) throws IOException {
        if (expectedSha256 == null || !expectedSha256.matches("(?i)[0-9a-f]{64}")) {
            throw new IllegalArgumentException("Expected SHA-256 must contain exactly 64 hexadecimal characters.");
        }
        byte[] actual = decodeHex(sha256(file));
        byte[] expected = decodeHex(expectedSha256.toLowerCase(Locale.ROOT));
        if (!MessageDigest.isEqual(actual, expected)) {
            throw new IOException("Model integrity check failed: SHA-256 does not match the approved manifest.");
        }
    }

    private static byte[] decodeHex(String value) {
        byte[] bytes = new byte[value.length() / 2];
        for (int i = 0; i < bytes.length; i++) {
            int high = Character.digit(value.charAt(i * 2), 16);
            int low = Character.digit(value.charAt(i * 2 + 1), 16);
            bytes[i] = (byte) ((high << 4) | low);
        }
        return bytes;
    }
}
