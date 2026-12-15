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
 * @param color ARGB colour from TTML {@code tts:color}, or 0 when the source gives the word
 *              no colour of its own and it follows the line/theme colour.
 */
public record Word(long startMs, long endMs, String text, @Nullable String romaji,
                   boolean endsWithSpace, @Nullable String ruby, int color) {

    public Word(long startMs, long endMs, String text, @Nullable String romaji,
                boolean endsWithSpace, @Nullable String ruby) {
        this(startMs, endMs, text, romaji, endsWithSpace, ruby, 0);
    }

    public Word(long startMs, long endMs, String text, @Nullable String romaji, boolean endsWithSpace) {
        this(startMs, endMs, text, romaji, endsWithSpace, null, 0);
    }

    public Word(long startMs, long endMs, String text) {
        this(startMs, endMs, text, null, false, null, 0);
    }
}
