package com.rate5.offlinefaceswap;

import android.graphics.Matrix;

import java.io.IOException;

/**
 * Reproduces FaceOcc's published POS alignment from 68 image-space landmarks.
 *
 * Input landmarks are in Android image coordinates (origin at top-left).
 * The returned affine matrix maps original-frame pixels into FaceOcc's
 * 256x256 aligned input. This is intentionally separate from GHOST alignment.
 */
public final class FaceOccAligner {
    public static final int INPUT_SIZE = 256;
    private static final double TARGET_SCALE = 116.0;
    private static final double[][] TEMPLATE = {
            {-0.31148657,  0.29036078,  0.13377953},
            { 0.30979887,  0.28972036,  0.13179526},
            { 0.00325350, -0.04617932,  0.55244243},
            {-0.25216928, -0.38133916,  0.22405732},
            { 0.24846620, -0.38128236,  0.22235769}
    };
    // FaceOcc's 68-point selection, converted to zero-based indices.
    private static final int[] PICK = {30, 36, 39, 42, 45, 48, 54};

    private FaceOccAligner() { }

    /** Returns frame-to-FaceOcc affine transform, matching face_align/align.py. */
    public static Matrix from68(float[][] landmarks, int frameHeight) throws IOException {
        if (landmarks == null || landmarks.length != 68 || frameHeight < 2) {
            throw new IOException("FaceOcc needs 68 valid landmarks and the frame height.");
        }
        double[][] imageFive = {
                point(landmarks[PICK[0]], frameHeight),
                mean(point(landmarks[PICK[1]], frameHeight), point(landmarks[PICK[2]], frameHeight)),
                mean(point(landmarks[PICK[3]], frameHeight), point(landmarks[PICK[4]], frameHeight)),
                point(landmarks[PICK[5]], frameHeight),
                point(landmarks[PICK[6]], frameHeight)
        };
        // FaceOcc reorders [left eye, right eye, nose, left mouth, right mouth].
        double[][] target = {
                imageFive[1], imageFive[2], imageFive[0], imageFive[3], imageFive[4]
        };

        double[] kx = leastSquares(TEMPLATE, target, 0);
        double[] ky = leastSquares(TEMPLATE, target, 1);
        double sx = Math.sqrt(kx[0]*kx[0] + kx[1]*kx[1] + kx[2]*kx[2]);
        double sy = Math.sqrt(ky[0]*ky[0] + ky[1]*ky[1] + ky[2]*ky[2]);
        double s = (sx + sy) * 0.5;
        if (!Double.isFinite(s) || s < 1.0e-6) throw new IOException("FaceOcc alignment is degenerate.");

        double scale = TARGET_SCALE / s;
        double dx = -(kx[3] * scale - INPUT_SIZE / 2.0);
        // POS operates in y-up coordinates; process_img converts back to image y-down.
        double dy = -((frameHeight - ky[3]) * scale - INPUT_SIZE / 2.0);
        float[] values = {
                (float) scale, 0f, (float) dx,
                0f, (float) scale, (float) dy,
                0f, 0f, 1f
        };
        Matrix result = new Matrix();
        result.setValues(values);
        return result;
    }

    private static double[] point(float[] p, int h) throws IOException {
        if (p == null || p.length < 2 || !Float.isFinite(p[0]) || !Float.isFinite(p[1])) {
            throw new IOException("FaceOcc received an invalid facial landmark.");
        }
        return new double[]{p[0], h - 1.0 - p[1]};
    }

    private static double[] mean(double[] a, double[] b) {
        return new double[]{(a[0]+b[0])*0.5, (a[1]+b[1])*0.5};
    }

    /** Solve the four-parameter least-squares POS system for one image axis. */
    private static double[] leastSquares(double[][] xyz, double[][] xy, int axis) throws IOException {
        double[][] normal = new double[4][5];
        for (int i = 0; i < 5; i++) {
            double[] row = {xyz[i][0], xyz[i][1], xyz[i][2], 1.0};
            for (int r = 0; r < 4; r++) {
                for (int c = 0; c < 4; c++) normal[r][c] += row[r] * row[c];
                normal[r][4] += row[r] * xy[i][axis];
            }
        }
        // Gaussian elimination with partial pivoting.
        for (int col = 0; col < 4; col++) {
            int pivot = col;
            for (int r = col + 1; r < 4; r++) {
                if (Math.abs(normal[r][col]) > Math.abs(normal[pivot][col])) pivot = r;
            }
            if (Math.abs(normal[pivot][col]) < 1.0e-10) throw new IOException("FaceOcc POS landmarks are singular.");
            double[] swap = normal[col]; normal[col] = normal[pivot]; normal[pivot] = swap;
            double divisor = normal[col][col];
            for (int c = col; c < 5; c++) normal[col][c] /= divisor;
            for (int r = 0; r < 4; r++) {
                if (r == col) continue;
                double factor = normal[r][col];
                for (int c = col; c < 5; c++) normal[r][c] -= factor * normal[col][c];
            }
        }
        return new double[]{normal[0][4], normal[1][4], normal[2][4], normal[3][4]};
    }
}
