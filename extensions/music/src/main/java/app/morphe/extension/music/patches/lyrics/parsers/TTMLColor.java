/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.parsers;

import androidx.annotation.Nullable;

import java.util.Locale;
import java.util.Map;

/**
 * Reads and writes TTML {@code tts:color} values as ARGB ints, with 0 for "no colour".
 *
 * <p>The forms in the wild are the CSS ones: {@code #RGB}, {@code #RGBA}, {@code #RRGGBB},
 * {@code #RRGGBBAA}, {@code rgb()}/{@code rgba()} with integer or percentage channels, and
 * colour names. A fully transparent colour reads as no colour, so it can never make text
 * invisible.
 */
final class TTMLColor {

    private TTMLColor() {
    }

    private static final Map<String, Integer> NAMED = Map.ofEntries(
            Map.entry("black", 0xFF000000),
            Map.entry("silver", 0xFFC0C0C0),
            Map.entry("gray", 0xFF808080),
            Map.entry("grey", 0xFF808080),
            Map.entry("white", 0xFFFFFFFF),
            Map.entry("maroon", 0xFF800000),
            Map.entry("red", 0xFFFF0000),
            Map.entry("purple", 0xFF800080),
            Map.entry("fuchsia", 0xFFFF00FF),
            Map.entry("magenta", 0xFFFF00FF),
            Map.entry("green", 0xFF008000),
            Map.entry("lime", 0xFF00FF00),
            Map.entry("olive", 0xFF808000),
            Map.entry("yellow", 0xFFFFFF00),
            Map.entry("navy", 0xFF000080),
            Map.entry("blue", 0xFF0000FF),
            Map.entry("teal", 0xFF008080),
            Map.entry("aqua", 0xFF00FFFF),
            Map.entry("cyan", 0xFF00FFFF),
            Map.entry("orange", 0xFFFFA500),
            Map.entry("pink", 0xFFFFC0CB),
            Map.entry("brown", 0xFFA52A2A),
            Map.entry("gold", 0xFFFFD700),
            Map.entry("violet", 0xFFEE82EE),
            Map.entry("indigo", 0xFF4B0082),
            Map.entry("coral", 0xFFFF7F50),
            Map.entry("salmon", 0xFFFA8072),
            Map.entry("khaki", 0xFFF0E68C),
            Map.entry("beige", 0xFFF5F5DC),
            Map.entry("ivory", 0xFFFFFFF0),
            Map.entry("turquoise", 0xFF40E0D0),
            Map.entry("skyblue", 0xFF87CEEB),
            Map.entry("lightblue", 0xFFADD8E6),
            Map.entry("lightgreen", 0xFF90EE90),
            Map.entry("darkblue", 0xFF00008B),
            Map.entry("darkgreen", 0xFF006400),
            Map.entry("darkred", 0xFF8B0000),
            Map.entry("hotpink", 0xFFFF69B4),
            Map.entry("deeppink", 0xFFFF1493),
            Map.entry("crimson", 0xFFDC143C),
            Map.entry("lavender", 0xFFE6E6FA),
            Map.entry("plum", 0xFFDDA0DD),
            Map.entry("orchid", 0xFFDA70D6),
            Map.entry("slateblue", 0xFF6A5ACD),
            Map.entry("steelblue", 0xFF4682B4),
            Map.entry("seagreen", 0xFF2E8B57),
            Map.entry("forestgreen", 0xFF228B22),
            Map.entry("limegreen", 0xFF32CD32),
            Map.entry("springgreen", 0xFF00FF7F),
            Map.entry("goldenrod", 0xFFDAA520),
            Map.entry("tomato", 0xFFFF6347),
            Map.entry("orangered", 0xFFFF4500),
            Map.entry("royalblue", 0xFF4169E1),
            Map.entry("midnightblue", 0xFF191970),
            Map.entry("dimgray", 0xFF696969),
            Map.entry("dimgrey", 0xFF696969),
            Map.entry("lightgray", 0xFFD3D3D3),
            Map.entry("lightgrey", 0xFFD3D3D3),
            Map.entry("darkgray", 0xFFA9A9A9),
            Map.entry("darkgrey", 0xFFA9A9A9),
            Map.entry("whitesmoke", 0xFFF5F5F5),
            Map.entry("snow", 0xFFFFFAFA),
            Map.entry("transparent", 0));

    /** {@return the ARGB colour, or 0 when {@code raw} is absent, unreadable, or transparent} */
    static int parse(@Nullable String raw) {
        if (raw == null) {
            return 0;
        }
        final String value = raw.trim().toLowerCase(Locale.ROOT);
        if (value.isEmpty()) {
            return 0;
        }
        try {
            if (value.startsWith("#")) {
                return parseHex(value.substring(1));
            }
            if (value.startsWith("rgb(") || value.startsWith("rgba(")) {
                return parseRgbFunction(value);
            }
            final Integer named = NAMED.get(value.replace(" ", ""));
            return named != null ? named : 0;
        } catch (NumberFormatException ex) {
            return 0;
        }
    }

    private static int parseHex(String hex) {
        final long parsed = Long.parseLong(hex, 16);
        final int argb = switch (hex.length()) {
            case 3 -> 0xFF000000
                    | expandNibble((int) (parsed >> 8) & 0xF) << 16
                    | expandNibble((int) (parsed >> 4) & 0xF) << 8
                    | expandNibble((int) parsed & 0xF);
            case 4 -> expandNibble((int) parsed & 0xF) << 24
                    | expandNibble((int) (parsed >> 12) & 0xF) << 16
                    | expandNibble((int) (parsed >> 8) & 0xF) << 8
                    | expandNibble((int) (parsed >> 4) & 0xF);
            case 6 -> 0xFF000000 | (int) parsed;
            case 8 -> (int) (parsed & 0xFF) << 24 | (int) (parsed >> 8);
            default -> 0;
        };
        return (argb >>> 24) == 0 ? 0 : argb;
    }

    private static int expandNibble(int nibble) {
        return nibble << 4 | nibble;
    }

    private static int parseRgbFunction(String value) {
        final int open = value.indexOf('(');
        final int close = value.lastIndexOf(')');
        if (close <= open) {
            return 0;
        }
        // Both the comma form and the CSS Color 4 space/slash form.
        final String[] parts = value.substring(open + 1, close).replace('/', ' ')
                .trim().split("[,\\s]+");
        if (parts.length < 3) {
            return 0;
        }
        final int r = channel(parts[0]);
        final int g = channel(parts[1]);
        final int b = channel(parts[2]);
        final int a = parts.length > 3 ? alpha(parts[3]) : 0xFF;
        if (a == 0) {
            return 0;
        }
        return a << 24 | r << 16 | g << 8 | b;
    }

    private static int channel(String part) {
        if (part.endsWith("%")) {
            return clamp255(Math.round(Float.parseFloat(part.substring(0, part.length() - 1))
                    * 255f / 100f));
        }
        return clamp255(Math.round(Float.parseFloat(part)));
    }

    private static int alpha(String part) {
        if (part.endsWith("%")) {
            return clamp255(Math.round(Float.parseFloat(part.substring(0, part.length() - 1))
                    * 255f / 100f));
        }
        final float value = Float.parseFloat(part);
        // CSS alpha is 0..1; a value above 1 is read as a 0..255 byte.
        return clamp255(Math.round(value <= 1f ? value * 255f : value));
    }

    private static int clamp255(int value) {
        return Math.max(0, Math.min(255, value));
    }

    /** {@return {@code #RRGGBB}, or {@code #RRGGBBAA} when the colour is not opaque} */
    static String format(int argb) {
        final int alpha = argb >>> 24;
        if (alpha == 0xFF) {
            return String.format(Locale.ROOT, "#%06X", argb & 0xFFFFFF);
        }
        return String.format(Locale.ROOT, "#%06X%02X", argb & 0xFFFFFF, alpha);
    }
}
