package com.rate5.offlinefaceswap;

import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/** Reads the float32 512x512 NumPy EMAP matrix used by ReSwapper/INSwapper. */
public final class EmapLoader {
    private static final int DIM = 512;
    private EmapLoader() { }

    public static float[][] load(InputStream stream) throws IOException {
        if (stream == null) throw new IOException("emap.npy is missing.");
        DataInputStream in = new DataInputStream(stream);
        byte[] magic = new byte[6];
        in.readFully(magic);
        if (magic[0] != (byte)0x93 || !"NUMPY".equals(new String(magic, 1, 5, StandardCharsets.US_ASCII))) {
            throw new IOException("emap.npy has an invalid NumPy header.");
        }
        int major = in.readUnsignedByte();
        in.readUnsignedByte();
        int headerLength = major == 1 ? readU16LE(in) : readI32LE(in);
        if (headerLength <= 0 || headerLength > 65536) throw new IOException("emap.npy header is invalid.");
        byte[] headerBytes = new byte[headerLength];
        in.readFully(headerBytes);
        String header = new String(headerBytes, StandardCharsets.US_ASCII);
        if (!(header.contains("'descr': '<f4'") || header.contains("\"descr\": \"<f4\"")
                || header.contains("'descr': '|f4'") || header.contains("'descr': '=f4'"))) {
            throw new IOException("emap.npy must contain little-endian float32 values.");
        }
        if (!header.matches("(?s).*'shape'\\s*:\\s*\\(\\s*512\\s*,\\s*512\\s*\\).*")
                && !header.matches("(?s).*\"shape\"\\s*:\\s*\\[\\s*512\\s*,\\s*512\\s*\\].*")) {
            throw new IOException("emap.npy must be a 512x512 matrix.");
        }
        byte[] bytes = new byte[DIM * DIM * 4];
        in.readFully(bytes);
        if (in.read() != -1) throw new IOException("emap.npy contains unexpected trailing data.");
        ByteBuffer data = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        float[][] matrix = new float[DIM][DIM];
        for (int row=0; row<DIM; row++) for (int col=0; col<DIM; col++) {
            float v=data.getFloat();
            if (!Float.isFinite(v)) throw new IOException("emap.npy contains invalid values.");
            matrix[row][col]=v;
        }
        return matrix;
    }

    public static float[] projectAndNormalize(float[] embedding, float[][] matrix) throws IOException {
        if (embedding == null || embedding.length != DIM || matrix == null || matrix.length != DIM)
            throw new IOException("ArcFace embedding or EMAP dimensions are invalid.");
        float[] out = new float[DIM];
        double norm=0;
        for (int j=0; j<DIM; j++) {
            double sum=0;
            for (int i=0; i<DIM; i++) {
                if (matrix[i] == null || matrix[i].length != DIM) throw new IOException("EMAP matrix shape is invalid.");
                sum += embedding[i] * matrix[i][j];
            }
            out[j]=(float)sum;
            norm += sum*sum;
        }
        if (!Double.isFinite(norm) || norm < 1e-20) throw new IOException("EMAP produced an invalid identity vector.");
        float scale=(float)(1.0/Math.sqrt(norm));
        for (int i=0; i<DIM; i++) out[i]*=scale;
        return out;
    }

    private static int readU16LE(DataInputStream in) throws IOException {
        return in.readUnsignedByte() | (in.readUnsignedByte()<<8);
    }
    private static int readI32LE(DataInputStream in) throws IOException {
        return in.readUnsignedByte() | (in.readUnsignedByte()<<8) | (in.readUnsignedByte()<<16) | (in.readUnsignedByte()<<24);
    }
}
