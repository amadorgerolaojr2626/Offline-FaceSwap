package com.rate5.offlinefaceswap;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.MotionEvent;
import android.view.View;

import java.util.List;

/** Preview that lets the user tap the exact detected face to process. */
public final class FaceSelectionView extends View {
    public interface OnFaceSelected { void onSelected(LocalFaceDetector.Detection face); }

    private final Bitmap bitmap;
    private final List<LocalFaceDetector.Detection> faces;
    private final OnFaceSelected callback;
    private final Paint imagePaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF imageRect = new RectF();

    public FaceSelectionView(Context context, Bitmap bitmap,
                             List<LocalFaceDetector.Detection> faces,
                             OnFaceSelected callback) {
        super(context);
        this.bitmap = bitmap;
        this.faces = faces;
        this.callback = callback;
        boxPaint.setColor(0xFFFFC107);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(4f);
        textPaint.setColor(0xFFFFFFFF);
        textPaint.setTextSize(30f);
        textPaint.setShadowLayer(4f, 1f, 1f, 0xFF000000);
        setLayerType(View.LAYER_TYPE_SOFTWARE, null);
    }

    @Override protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (bitmap == null || bitmap.isRecycled()) return;
        float scale = Math.min(getWidth() / (float) bitmap.getWidth(),
                getHeight() / (float) bitmap.getHeight());
        float w = bitmap.getWidth() * scale, h = bitmap.getHeight() * scale;
        float left = (getWidth() - w) / 2f, top = (getHeight() - h) / 2f;
        imageRect.set(left, top, left + w, top + h);
        canvas.drawBitmap(bitmap, null, imageRect, imagePaint);
        for (int i = 0; i < faces.size(); i++) {
            android.graphics.Rect b = faces.get(i).bounds;
            float l = left + b.left * scale, t = top + b.top * scale;
            float r = left + b.right * scale, bottom = top + b.bottom * scale;
            canvas.drawRect(l, t, r, bottom, boxPaint);
            canvas.drawText(String.valueOf(i + 1), l + 8f, t + 34f, textPaint);
        }
    }

    @Override public boolean onTouchEvent(MotionEvent event) {
        if (event.getAction() != MotionEvent.ACTION_UP || faces.isEmpty()) return true;
        if (!imageRect.contains(event.getX(), event.getY())) return true;
        float scale = imageRect.width() / bitmap.getWidth();
        float x = (event.getX() - imageRect.left) / scale;
        float y = (event.getY() - imageRect.top) / scale;
        for (LocalFaceDetector.Detection face : faces) {
            if (face.bounds.contains((int) x, (int) y) && face.fivePointLandmarks != null) {
                callback.onSelected(face);
                return true;
            }
        }
        return true;
    }
}
