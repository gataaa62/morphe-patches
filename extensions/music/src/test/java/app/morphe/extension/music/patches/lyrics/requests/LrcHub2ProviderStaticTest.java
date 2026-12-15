/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.requests;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.junit.Before;
import org.junit.Test;

import java.util.List;

import app.morphe.extension.music.patches.lyrics.LyricsTestEnv;
import app.morphe.extension.music.patches.lyrics.model.Lyrics;
import app.morphe.extension.music.patches.lyrics.model.LyricsLine;
import app.morphe.extension.music.patches.lyrics.model.TrackInfo;
import app.morphe.extension.music.patches.lyrics.model.Word;

/** Unit tests for the static helpers of {@link LrcHub2Provider}: offsets, alignment, shifting. */
public class LrcHub2ProviderStaticTest {

    @Before
    public void setUp() {
        LyricsTestEnv.bootstrap();
    }

    // -- buildUrl --

    @Test
    public void buildUrlEncodesSpaceAsPercent20() throws Exception {
        String url = LrcHub2Provider.buildUrl(new TrackInfo("A B+C", "Some Artist", "", 0));
        assertEquals("https://lrchub.coreone.work/api/lyrics"
                + "?track=A%20B%2BC&artist=Some%20Artist", url);
    }

    // -- linkOffsetMs --

    @Test
    public void linkOffsetMatchesVideoLink() throws JSONException {
        JSONObject root = new JSONObject().put("video_links", new JSONArray()
                .put(new JSONObject().put("video_id", "otherVideo1").put("offset_ms", 1000))
                .put(new JSONObject().put("video_id", "playingVid1").put("offset_ms", 39660)));
        assertEquals(39660L, LrcHub2Provider.linkOffsetMs(root, "playingVid1"));
    }

    @Test
    public void linkOffsetExtractsIdFromUrlWhenIdInvalid() throws JSONException {
        JSONObject root = new JSONObject().put("video_links", new JSONArray()
                .put(new JSONObject()
                        .put("video_id", "!!")
                        .put("video_url", "https://youtu.be/abcDEF123_-?si=xyz")
                        .put("offset_ms", 25660)));
        assertEquals(25660L, LrcHub2Provider.linkOffsetMs(root, "abcDEF123_-"));
    }

    @Test
    public void linkOffsetFallsBackToTopLevelPair() throws JSONException {
        JSONObject root = new JSONObject()
                .put("video_links", new JSONArray()
                        .put(new JSONObject().put("video_id", "otherVideo1")
                                .put("offset_ms", 1000)))
                .put("video_id", "playingVid1")
                .put("offset_ms", 5000);
        assertEquals(5000L, LrcHub2Provider.linkOffsetMs(root, "playingVid1"));
    }

    @Test
    public void linkOffsetZeroWhenNothingMatches() throws JSONException {
        JSONObject root = new JSONObject()
                .put("video_id", "otherVideo1")
                .put("offset_ms", 5000);
        assertEquals(0L, LrcHub2Provider.linkOffsetMs(root, "playingVid1"));
        assertEquals(0L, LrcHub2Provider.linkOffsetMs(root, ""));
        assertEquals(0L, LrcHub2Provider.linkOffsetMs(root, null));
    }

    // -- offsetValue --

    @Test
    public void offsetValueGuardsAndClamps() {
        assertEquals(39660L, LrcHub2Provider.offsetValue(39660));
        assertEquals(39660L, LrcHub2Provider.offsetValue("39660"));
        assertEquals(3_600_000L, LrcHub2Provider.offsetValue(99_999_999L));
        assertEquals(-3_600_000L, LrcHub2Provider.offsetValue(-99_999_999L));
        assertEquals(0L, LrcHub2Provider.offsetValue(null));
        assertEquals(0L, LrcHub2Provider.offsetValue("not a number"));
        assertEquals(0L, LrcHub2Provider.offsetValue(Double.NaN));
        assertEquals(0L, LrcHub2Provider.offsetValue(Double.POSITIVE_INFINITY));
        assertEquals(0L, LrcHub2Provider.offsetValue(new JSONObject()));
    }

    // -- alignShiftMs --

    private static Lyrics lyricsStartingAt(long startMs) {
        return new Lyrics(List.of(new LyricsLine(startMs, "Hello")), "LRCHub2", true,
                null, null, null, null, null, null, null);
    }

    @Test
    public void alignShiftMovesTtmlToDynamicFirstLine() {
        assertEquals(-600L, LrcHub2Provider.alignShiftMs(
                lyricsStartingAt(1600), "[ti:Song]\n[00:01.00]Hello"));
    }

    @Test
    public void alignShiftIgnoresSmallAndHugeGaps() {
        assertEquals(0L, LrcHub2Provider.alignShiftMs(
                lyricsStartingAt(1030), "[00:01.00]Hello"));
        assertEquals(0L, LrcHub2Provider.alignShiftMs(
                lyricsStartingAt(60_000), "[00:01.00]Hello"));
        assertEquals(0L, LrcHub2Provider.alignShiftMs(lyricsStartingAt(1600), null));
        assertEquals(0L, LrcHub2Provider.alignShiftMs(
                lyricsStartingAt(LyricsLine.NO_TIME), "[00:01.00]Hello"));
    }

    // -- shiftedLyrics --

    @Test
    public void shiftedLyricsMovesWordsAndFloorsAtZero() {
        Lyrics lyrics = new Lyrics(List.of(
                new LyricsLine(100, 900, "Hello",
                        List.of(new Word(100, 900, "Hello"))),
                new LyricsLine(LyricsLine.NO_TIME, "Untimed")),
                "LRCHub2", true, null, null, null, null, "raw", "lrc", null);
        Lyrics shifted = LrcHub2Provider.shiftedLyrics(lyrics, -600);
        assertEquals(0L, shifted.lines().get(0).startTimeMs());
        assertEquals(300L, shifted.lines().get(0).endTimeMs());
        assertEquals(0L, shifted.lines().get(0).words().get(0).startMs());
        assertEquals(300L, shifted.lines().get(0).words().get(0).endMs());
        assertEquals(LyricsLine.NO_TIME, shifted.lines().get(1).startTimeMs());
        // The unshifted raw source is dropped so the cache cannot undo the shift.
        assertNull(shifted.rawFormat());
        assertNull(shifted.formatType());
    }

    @Test
    public void shiftedLyricsZeroShiftKeepsRaw() {
        Lyrics lyrics = lyricsStartingAt(1000);
        assertTrue(LrcHub2Provider.shiftedLyrics(lyrics, 0) == lyrics);
    }

    // -- parseResponse --

    @Test
    public void parseResponseDynamicShiftedByVideoOffset() throws JSONException {
        JSONObject root = new JSONObject()
                .put("dynamic_lrc", "[00:01.00]<00:01.00>Hel<00:01.50>lo<00:02.00>\n"
                        + "[00:03.00]World")
                .put("video_links", new JSONArray().put(new JSONObject()
                        .put("video_id", "playingVid1").put("offset_ms", 39660)));
        Lyrics lyrics = LrcHub2Provider.parseResponse(root, "playingVid1");
        assertEquals("LRCHub2 (video)", lyrics.providerName());
        assertEquals(40660L, lyrics.lines().get(0).startTimeMs());
        assertTrue(lyrics.lines().get(0).hasWords());
        assertEquals(40660L, lyrics.lines().get(0).words().get(0).startMs());
    }

    @Test
    public void parseResponseUnmatchedVideoStaysOnRecordingClock() throws JSONException {
        JSONObject root = new JSONObject()
                .put("synced_lyrics", "[00:01.00]Hello\n[00:03.00]World")
                .put("video_id", "otherVideo1")
                .put("offset_ms", 39660);
        Lyrics lyrics = LrcHub2Provider.parseResponse(root, "playingVid1");
        assertEquals("LRCHub2", lyrics.providerName());
        assertEquals(1000L, lyrics.lines().get(0).startTimeMs());
    }

    @Test
    public void parseResponsePrefetchMustNameTheSuccessorVideo() throws JSONException {
        // The prefetch regression: asking with the playing track's id (or none)
        // leaves the successor music video's lyrics unshifted, so the prefetcher
        // passes the successor's id to fetchForVideo instead.
        JSONObject root = new JSONObject()
                .put("synced_lyrics", "[00:01.00]Hello\\n[00:03.00]World")
                .put("video_links", new JSONArray().put(new JSONObject()
                        .put("video_id", "successorMV").put("offset_ms", 39660)));
        Lyrics asPlaying = LrcHub2Provider.parseResponse(root, "playingVid1");
        assertEquals("LRCHub2", asPlaying.providerName());
        assertEquals(1000L, asPlaying.lines().get(0).startTimeMs());

        Lyrics asSuccessor = LrcHub2Provider.parseResponse(root, "successorMV");
        assertEquals("LRCHub2 (video)", asSuccessor.providerName());
        assertEquals(40660L, asSuccessor.lines().get(0).startTimeMs());
    }

    @Test
    public void parseResponsePlainAndInstrumental() throws JSONException {
        Lyrics plain = LrcHub2Provider.parseResponse(
                new JSONObject().put("plain_lyrics", "Hello\nWorld"), "playingVid1");
        assertEquals(2, plain.lines().size());
        assertTrue(!plain.synced());

        assertNull(LrcHub2Provider.parseResponse(new JSONObject()
                .put("instrumental", true)
                .put("synced_lyrics", "[00:01.00]Hello"), "playingVid1"));
        assertNull(LrcHub2Provider.parseResponse(new JSONObject(), "playingVid1"));
        assertNull(LrcHub2Provider.parseResponse(null, "playingVid1"));
    }
}
