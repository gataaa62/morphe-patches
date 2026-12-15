/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches/pull/2269
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.ui;

import androidx.annotation.Nullable;

/**
 * One word or syllable of a line: its offsets in the text, its time range, and the readings
 * drawn for it.
 *
 * @param hasTrailingSpace Whether a space follows the word, which a syllable reading keeps so
 *                         the readings of two words do not run together.
 * @param ruby             The furigana drawn above the word.
 * @param averaged         The line's own time spread evenly over its words, not the source's
 *                         word timings.
 * @param wordGroup        Same id for all timings inside one dictionary word; -1 when unknown.
 * @param color            ARGB colour from TTML {@code tts:color}, or 0 for the theme/duet
 *                         colour. With {@code colorBottom} set this is the top half's colour.
 * @param colorBottom      ARGB colour of the bottom half for an angle-0 {@code muse:gradient}
 *                         vertical split, or 0 for a single colour.
 */
public record WordTiming(int start, int end, long startMs, long endMs,
                         @Nullable String romaji, boolean hasTrailingSpace,
                         @Nullable String ruby, boolean averaged, int wordGroup, int color,
                         int colorBottom) {

    public WordTiming(int start, int end, long startMs, long endMs,
                      @Nullable String romaji, boolean hasTrailingSpace,
                      @Nullable String ruby, boolean averaged, int wordGroup, int color) {
        this(start, end, startMs, endMs, romaji, hasTrailingSpace, ruby, averaged, wordGroup,
                color, 0);
    }

    public WordTiming(int start, int end, long startMs, long endMs,
                      @Nullable String romaji, boolean hasTrailingSpace,
                      @Nullable String ruby, boolean averaged, int wordGroup) {
        this(start, end, startMs, endMs, romaji, hasTrailingSpace, ruby, averaged, wordGroup, 0, 0);
    }

    public WordTiming(int start, int end, long startMs, long endMs,
                      @Nullable String romaji, boolean hasTrailingSpace,
                      @Nullable String ruby) {
        this(start, end, startMs, endMs, romaji, hasTrailingSpace, ruby, false, -1, 0, 0);
    }

    public WordTiming(int start, int end, long startMs, long endMs,
                      @Nullable String romaji, boolean hasTrailingSpace,
                      @Nullable String ruby, boolean averaged) {
        this(start, end, startMs, endMs, romaji, hasTrailingSpace, ruby, averaged, -1, 0, 0);
    }

    public WordTiming(int start, int end, long startMs, long endMs,
                      @Nullable String romaji, boolean hasTrailingSpace, boolean averaged) {
        this(start, end, startMs, endMs, romaji, hasTrailingSpace, null, averaged, -1, 0, 0);
    }

    public WordTiming(int start, int end, long startMs, long endMs,
                      @Nullable String romaji, boolean hasTrailingSpace) {
        this(start, end, startMs, endMs, romaji, hasTrailingSpace, null, false, -1, 0, 0);
    }
}
