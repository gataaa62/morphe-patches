/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.ui;

import android.graphics.Canvas;
import android.graphics.Paint;
import android.text.style.ReplacementSpan;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

/**
 * An angle-0 {@code muse:gradient}: the top half of the glyphs in one colour, the
 * bottom half in another, split at the middle of the font's ascent/descent box.
 *
 * <p>Drawn as a replacement span so both halves land in the base text and in the sung
 * overlay alike, with the colours taken as given the way a foreground colour span
 * takes its colour.
 */
final class VerticalSplitSpan extends ReplacementSpan {

    private final int topColor;
    private final int bottomColor;

    VerticalSplitSpan(int topColor, int bottomColor) {
        this.topColor = topColor;
        this.bottomColor = bottomColor;
    }

    int topColor() {
        return topColor;
    }

    int bottomColor() {
        return bottomColor;
    }

    /** The y the split falls at for text drawn on {@code baseline}. */
    static float splitY(Paint paint, float baseline) {
        Paint.FontMetrics fm = paint.getFontMetrics();
        return baseline + (fm.ascent + fm.descent) / 2f;
    }

    @Override
    public int getSize(@NonNull Paint paint, CharSequence text, int start, int end,
                       @Nullable Paint.FontMetricsInt fm) {
        if (fm != null) {
            paint.getFontMetricsInt(fm);
        }
        return (int) Math.ceil(paint.measureText(text, start, end));
    }

    @Override
    public void draw(@NonNull Canvas canvas, CharSequence text, int start, int end,
                     float x, int top, int y, int bottom, @NonNull Paint paint) {
        final int prevColor = paint.getColor();
        final float split = splitY(paint, y);
        final float width = paint.measureText(text, start, end);
        canvas.save();
        canvas.clipRect(x, top, x + width, split);
        paint.setColor(topColor);
        canvas.drawText(text, start, end, x, y, paint);
        canvas.restore();
        canvas.save();
        canvas.clipRect(x, split, x + width, bottom);
        paint.setColor(bottomColor);
        canvas.drawText(text, start, end, x, y, paint);
        canvas.restore();
        paint.setColor(prevColor);
    }
}
