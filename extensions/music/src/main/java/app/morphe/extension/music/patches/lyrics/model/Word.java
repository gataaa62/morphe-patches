/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches/pull/2625
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.model;

import androidx.annotation.Nullable;

/**
 * One timed word or syllable of a line.
 *
 * @param color       ARGB colour from TTML {@code tts:color} (or a resolved
 *                    {@code muse:gradient}), or 0 when the source gives the word no colour
 *                    of its own and it follows the line/theme colour. With
 *                    {@code colorBottom} set this is the top half's colour.
 * @param colorBottom ARGB colour of the bottom half for an angle-0 {@code muse:gradient}
 *                    vertical split, or 0 when the word is a single colour.
 */
public record Word(long startMs, long endMs, String text, @Nullable String romaji,
                   boolean endsWithSpace, @Nullable String ruby, int color, int colorBottom) {

    public Word(long startMs, long endMs, String text, @Nullable String romaji,
                boolean endsWithSpace, @Nullable String ruby, int color) {
        this(startMs, endMs, text, romaji, endsWithSpace, ruby, color, 0);
    }

    public Word(long startMs, long endMs, String text, @Nullable String romaji,
                boolean endsWithSpace, @Nullable String ruby) {
        this(startMs, endMs, text, romaji, endsWithSpace, ruby, 0, 0);
    }

    public Word(long startMs, long endMs, String text, @Nullable String romaji, boolean endsWithSpace) {
        this(startMs, endMs, text, romaji, endsWithSpace, null, 0, 0);
    }

    public Word(long startMs, long endMs, String text) {
        this(startMs, endMs, text, null, false, null, 0, 0);
    }
}
