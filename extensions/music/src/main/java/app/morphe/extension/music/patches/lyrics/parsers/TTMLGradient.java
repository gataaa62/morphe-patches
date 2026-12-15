/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.parsers;

import androidx.annotation.Nullable;

/**
 * A {@code muse:gradient} value: {@code "#c1,#c2"} or {@code "#c1,#c2,angle"}, as the
 * LRCHub2 player and the TTML colouring tool write it.
 *
 * <p>Angle 0 is a vertical split: the top half of each glyph takes the first colour and
 * the bottom half the second. Any other angle (or none) interpolates along the line,
 * each word taking the colour at its centre by character count, which the parser
 * resolves into plain per-word colours. Colours read through {@link TTMLColor}, so hex
 * and colour names work; {@code rgb()} cannot, as its commas would split the value.
 *
 * @param color1   ARGB of the first (left / top) colour, never 0.
 * @param color2   ARGB of the second (right / bottom) colour, never 0.
 * @param vertical Whether this is the angle-0 top/bottom split.
 */
record TTMLGradient(int color1, int color2, boolean vertical) {

    /** {@return the gradient, or null when {@code raw} is absent or does not read} */
    @Nullable
    static TTMLGradient parse(@Nullable String raw) {
        if (raw == null) {
            return null;
        }
        final String[] parts = raw.split(",", -1);
        if (parts.length < 2) {
            return null;
        }
        final int color1 = TTMLColor.parse(parts[0]);
        final int color2 = TTMLColor.parse(parts[1]);
        if (color1 == 0 || color2 == 0) {
            return null;
        }
        boolean vertical = false;
        if (parts.length >= 3) {
            String angle = parts[2].trim();
            if (angle.endsWith("deg")) {
                angle = angle.substring(0, angle.length() - 3).trim();
            }
            try {
                vertical = Double.parseDouble(angle) == 0.0;
            } catch (NumberFormatException ex) {
                // An unreadable angle interpolates along the line, as in the player.
                vertical = false;
            }
        }
        return new TTMLGradient(color1, color2, vertical);
    }

    /** {@return the interpolated ARGB at {@code t} (0 at the first colour, 1 at the second)} */
    int colorAt(double t) {
        final double f = Math.max(0.0, Math.min(1.0, t));
        return channel(color1, color2, 24, f) << 24
                | channel(color1, color2, 16, f) << 16
                | channel(color1, color2, 8, f) << 8
                | channel(color1, color2, 0, f);
    }

    private static int channel(int from, int to, int shift, double f) {
        final int a = from >>> shift & 0xFF;
        final int b = to >>> shift & 0xFF;
        return (int) Math.round(a + (b - a) * f);
    }
}
