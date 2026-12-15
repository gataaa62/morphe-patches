/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.requests;

import androidx.annotation.Nullable;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.io.UnsupportedEncodingException;
import java.net.HttpURLConnection;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import app.morphe.extension.music.patches.lyrics.model.Lyrics;
import app.morphe.extension.music.patches.lyrics.model.LyricsLine;
import app.morphe.extension.music.patches.lyrics.model.TrackInfo;
import app.morphe.extension.music.patches.lyrics.model.Word;
import app.morphe.extension.music.patches.lyrics.parsers.LRCParser;
import app.morphe.extension.music.patches.lyrics.parsers.TTMLParser;
import app.morphe.extension.music.shared.VideoInformation;
import app.morphe.extension.shared.Logger;
import app.morphe.extension.shared.requests.Requester;

/**
 * LRCHub2 (lrchub.coreone.work), a community database strong on Japanese tracks,
 * including word-timed TTML with background vocals.
 *
 * <p>One call by title and artist. The answer holds several shapes of the same
 * lyrics; the TTML ({@code animated_lyrics}) is preferred, then the dynamic
 * (word-tagged) LRC, then the line LRC, then plain text.
 *
 * <p>The service answers 503 SERVER_BUSY intermittently under load, so a failed
 * attempt is retried a few times before giving up — bounded, because this source
 * races the others and a long retry chain would hold the panel open.
 *
 * <p>The stamps are timed against the recording. The answer also links the videos
 * the lyrics were matched to ({@code video_links}, each with an {@code offset_ms}):
 * a music video often carries an intro the recording does not, so the same lyric
 * lands later in the video than its stamp says. Where the track actually playing
 * <em>is</em> one of those videos, every stamp is moved by that link's offset
 * before the lines are handed back, so the panel follows the video. The sign
 * follows the LRCHub2 player's own conversion (lyric time = video time − offset),
 * which is the same thing as adding the offset to each stamp. No matching link,
 * no shift — the lyrics stay on the recording's clock, which is also what a
 * companion music video wants: there the audio is the recording and only the
 * picture follows, so an audio-version track matches no video link and is left
 * alone. Lyrics shifted onto a video's clock carry a {@code (video)} qualifier in
 * the provider name, which is how {@code LyricsMatch} knows SponsorBlock segments
 * must not be subtracted from playback time a second time.
 */
public final class LrcHub2Provider implements LyricsProvider {

    private static final String API_URL = "https://lrchub.coreone.work/api/lyrics";
    private static final String SOURCE_URL = "https://lrchub.coreone.work/";

    /** Provider name for lyrics shifted onto a linked video's clock. */
    static final String VIDEO_PROVIDER_NAME = "LRCHub2 (video)";

    private static final int ATTEMPTS = 3;
    private static final long RETRY_BASE_MS = 1_200L;

    /** The player's own bound on a link offset; past this it is a bad row, not an intro. */
    private static final long MAX_OFFSET_MS = 3_600_000L;

    /** How far the TTML may sit from the dynamic LRC before it is a different timing, not drift. */
    private static final long MAX_ALIGN_SHIFT_MS = 5_000L;
    private static final long MIN_ALIGN_SHIFT_MS = 50L;

    private static final Pattern LRC_STAMP =
            Pattern.compile("\\[(\\d+):(\\d{2})(?:\\.(\\d{1,3}))?]");
    private static final Pattern VIDEO_ID = Pattern.compile("^[A-Za-z0-9_-]{6,20}$");
    private static final Pattern VIDEO_URL_ID =
            Pattern.compile("(?:[?&]v=|youtu\\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{6,20})");

    @Override
    public String name() {
        return "LRCHub2";
    }

    @Nullable
    @Override
    public FetchResult fetch(TrackInfo track) {
        return fetchForVideo(track, VideoInformation.getVideoId());
    }

    /**
     * Fetches for a named video instead of the one playing: the prefetcher asks
     * about the successor while another track is still on, and the offset has to
     * be the successor's, not the playing track's. A null or empty id matches no
     * link, so the lyrics stay on the recording's clock.
     */
    @Nullable
    public FetchResult fetchForVideo(TrackInfo track, @Nullable String videoId) {
        if (track.title() == null || track.title().isEmpty()
                || track.artist() == null || track.artist().isEmpty()) {
            return null;
        }
        final String url;
        try {
            url = buildUrl(track);
        } catch (UnsupportedEncodingException ex) {
            Logger.printDebug(() -> name() + " encode failure", ex);
            return null;
        }
        final JSONObject root = request(url);
        if (root == null) {
            return null;
        }
        // The answer carries no source title/artist/duration to score against; the
        // service matched it to the queried terms, as LyricsPlus is trusted to do.
        return FetchResult.of(parseResponse(root, videoId), track);
    }

    static String buildUrl(TrackInfo track) throws UnsupportedEncodingException {
        return API_URL + "?track=" + encode(track.title())
                + "&artist=" + encode(track.artist());
    }

    /** A space is encoded as {@code %20}, never the query-string {@code +}. */
    private static String encode(String value) throws UnsupportedEncodingException {
        return LyricsRequests.encode(value).replace("+", "%20");
    }

    /** The response of the API, retrying the intermittent 503; null when it has nothing. */
    @Nullable
    private JSONObject request(String url) {
        for (int attempt = 0; attempt < ATTEMPTS; attempt++) {
            HttpURLConnection connection = null;
            try {
                connection = LyricsRequests.openConnection(url);
                final int code = connection.getResponseCode();
                if (code == Requester.HTTP_STATUS_CODE_SUCCESS) {
                    return Requester.parseJSONObject(connection);
                }
                if (code == 404) {
                    return null;
                }
                if (code != 503) {
                    LyricsRequests.logFailure(name(), connection);
                    return null;
                }
                final int attemptNumber = attempt + 1;
                Logger.printDebug(() -> name() + " request busy (503), attempt "
                        + attemptNumber + " of " + ATTEMPTS);
            } catch (IOException | JSONException ex) {
                if (Thread.currentThread().isInterrupted()) {
                    return null;
                }
                Logger.printDebug(() -> "Could not fetch LRCHub2 lyrics", ex);
            } finally {
                if (connection != null) {
                    connection.disconnect();
                }
            }
            if (attempt < ATTEMPTS - 1) {
                try {
                    Thread.sleep(RETRY_BASE_MS * (attempt + 1));
                } catch (InterruptedException ex) {
                    Thread.currentThread().interrupt();
                    return null;
                }
            }
        }
        return null;
    }

    /** One answer, in the best shape it carries, shifted onto the playing video if linked. */
    @Nullable
    static Lyrics parseResponse(@Nullable JSONObject root, @Nullable String videoId) {
        if (root == null || root.optBoolean("instrumental", false)) {
            return null;
        }
        final long offsetMs = linkOffsetMs(root, videoId);
        final String providerName = offsetMs != 0 ? VIDEO_PROVIDER_NAME : "LRCHub2";

        final String dynamic = firstNonBlank(
                LyricsRequests.optString(root, "dynamic_lrc"),
                LyricsRequests.optString(root, "dynamic_lyrics"));
        final String synced = firstNonBlank(
                LyricsRequests.optString(root, "synced_lyrics"),
                LyricsRequests.optString(root, "lyrics"));

        final String ttml = LyricsRequests.optString(root, "animated_lyrics");
        if (ttml != null) {
            final Lyrics lyrics = TTMLParser.ttmlToLyrics(ttml, providerName, SOURCE_URL);
            if (lyrics != null && !lyrics.isEmpty()) {
                // Align to the dynamic LRC first, then the video offset, in one shift
                // so the two never stack twice.
                final long alignMs = alignShiftMs(lyrics,
                        dynamic != null ? dynamic : LyricsRequests.optString(root, "synced_lyrics"));
                return shiftedLyrics(lyrics, alignMs + offsetMs);
            }
        }
        if (dynamic != null) {
            final Lyrics lyrics = parseLrc(dynamic, providerName);
            if (lyrics != null) {
                return shiftedLyrics(lyrics, offsetMs);
            }
        }
        if (synced != null) {
            final Lyrics lyrics = parseLrc(synced, providerName);
            if (lyrics != null) {
                return shiftedLyrics(lyrics, offsetMs);
            }
        }
        final String plain = LyricsRequests.optString(root, "plain_lyrics");
        if (plain != null) {
            // Plain text has no stamps to move; shifting it would invent a timing.
            final List<LyricsLine> lines = LRCParser.parsePlain(plain);
            if (!lines.isEmpty()) {
                return new Lyrics(lines, "LRCHub2", false,
                        null, null, null, null, plain, "plain", SOURCE_URL);
            }
        }
        return null;
    }

    @Nullable
    private static String firstNonBlank(@Nullable String first, @Nullable String second) {
        return first != null ? first : second;
    }

    @Nullable
    private static Lyrics parseLrc(String lrc, String providerName) {
        final LRCParser.LrcParseResult result = LRCParser.parseSyncedWithCreditLines(lrc);
        if (result.lines.isEmpty()) {
            return null;
        }
        return new Lyrics(result.lines, providerName, true,
                null, null, null, null,
                result.creditLines.isEmpty() ? null : result.creditLines,
                lrc, "lrc", SOURCE_URL, null, null);
    }

    /**
     * The {@code offset_ms} of the video link naming {@code videoId}, or 0 where the
     * playing track is none of the linked videos. The top-level
     * {@code video_id}/{@code offset_ms} pair is the older spelling of a single link
     * and is honoured the same way when no entry in {@code video_links} matches.
     */
    static long linkOffsetMs(JSONObject root, @Nullable String videoId) {
        if (videoId == null || videoId.isEmpty()) {
            return 0L;
        }
        final JSONArray links = root.optJSONArray("video_links");
        if (links != null) {
            for (int i = 0; i < links.length(); i++) {
                final JSONObject link = links.optJSONObject(i);
                if (link != null && videoId.equals(resolvedId(link))) {
                    return offsetValue(link.opt("offset_ms"));
                }
            }
        }
        final String topVideoId = LyricsRequests.optString(root, "video_id");
        if (topVideoId != null && videoId.equals(topVideoId.trim())) {
            return offsetValue(root.opt("offset_ms"));
        }
        return 0L;
    }

    /** A linked video's id, from its id field or, failing that, its URL. */
    @Nullable
    private static String resolvedId(JSONObject link) {
        final String id = LyricsRequests.optString(link, "video_id");
        if (id != null && VIDEO_ID.matcher(id.trim()).matches()) {
            return id.trim();
        }
        final String url = LyricsRequests.optString(link, "video_url");
        if (url != null) {
            final Matcher matcher = VIDEO_URL_ID.matcher(url);
            if (matcher.find()) {
                return matcher.group(1);
            }
        }
        return null;
    }

    /**
     * An offset as the service sent it — a number in every answer seen, but read
     * loosely so a stringly-typed or missing one costs the offset, not the whole
     * response. Non-finite or absurd values are dropped/clamped to the player's
     * bound rather than trusted.
     */
    static long offsetValue(@Nullable Object raw) {
        final double value;
        if (raw instanceof Number number) {
            value = number.doubleValue();
        } else if (raw instanceof String text) {
            try {
                value = Double.parseDouble(text.trim());
            } catch (NumberFormatException ex) {
                return 0L;
            }
        } else {
            return 0L;
        }
        if (!Double.isFinite(value)) {
            return 0L;
        }
        return Math.max(-MAX_OFFSET_MS, Math.min(MAX_OFFSET_MS, Math.round(value)));
    }

    /**
     * The TTML's stamps can sit a beat after the dynamic LRC's for the same song.
     * Where both are present, the shift that starts the TTML's first line where the
     * LRC's does — the LRC is the one timed against the recording these lyrics were
     * submitted for. A gap too large to be drift, or too small to matter, is no shift.
     */
    static long alignShiftMs(Lyrics ttmlLyrics, @Nullable String lrc) {
        if (lrc == null || ttmlLyrics.lines().isEmpty()) {
            return 0L;
        }
        final long firstStartMs = ttmlLyrics.lines().get(0).startTimeMs();
        if (firstStartMs == LyricsLine.NO_TIME) {
            return 0L;
        }
        final Matcher matcher = LRC_STAMP.matcher(lrc);
        if (!matcher.find()) {
            return 0L;
        }
        final String fraction = matcher.group(3);
        final long lrcFirstMs = Long.parseLong(matcher.group(1)) * 60_000L
                + Long.parseLong(matcher.group(2)) * 1_000L
                + (fraction == null ? 0L : LyricsRequests.fractionToMs(fraction));
        final long shift = lrcFirstMs - firstStartMs;
        if (shift < -MAX_ALIGN_SHIFT_MS || shift > MAX_ALIGN_SHIFT_MS
                || (shift >= -MIN_ALIGN_SHIFT_MS && shift <= MIN_ALIGN_SHIFT_MS)) {
            return 0L;
        }
        return shift;
    }

    /**
     * Every stamp moved by {@code shiftMs}, floored at 0; untimed lines and words
     * stay untimed. The raw source is dropped when the stamps move: it still holds
     * the unshifted timing, and the cache re-reads TTML from it, which would undo
     * the shift on the next play.
     */
    static Lyrics shiftedLyrics(Lyrics lyrics, long shiftMs) {
        if (shiftMs == 0L) {
            return lyrics;
        }
        return new Lyrics(
                shiftedLines(lyrics.lines(), shiftMs),
                lyrics.providerName(),
                lyrics.synced(),
                shiftedLines(lyrics.romanization(), shiftMs),
                shiftedLineMap(lyrics.translations(), shiftMs),
                shiftedLineMap(lyrics.romanizations(), shiftMs),
                lyrics.songwriters(),
                lyrics.credits(),
                null,
                null,
                lyrics.sourceUrl(),
                lyrics.about(),
                lyrics.agentNames());
    }

    @Nullable
    private static List<LyricsLine> shiftedLines(@Nullable List<LyricsLine> lines, long shiftMs) {
        if (lines == null) {
            return null;
        }
        final List<LyricsLine> shifted = new ArrayList<>(lines.size());
        for (LyricsLine line : lines) {
            shifted.add(shiftedLine(line, shiftMs));
        }
        return shifted;
    }

    @Nullable
    private static Map<String, List<LyricsLine>> shiftedLineMap(
            @Nullable Map<String, List<LyricsLine>> map, long shiftMs) {
        if (map == null) {
            return null;
        }
        final Map<String, List<LyricsLine>> shifted = new HashMap<>(map.size());
        for (Map.Entry<String, List<LyricsLine>> entry : map.entrySet()) {
            shifted.put(entry.getKey(), shiftedLines(entry.getValue(), shiftMs));
        }
        return shifted;
    }

    private static LyricsLine shiftedLine(LyricsLine line, long shiftMs) {
        List<Word> words = line.words();
        if (!words.isEmpty()) {
            final List<Word> shiftedWords = new ArrayList<>(words.size());
            for (Word word : words) {
                shiftedWords.add(new Word(
                        shiftedStamp(word.startMs(), shiftMs),
                        shiftedStamp(word.endMs(), shiftMs),
                        word.text(), word.romaji(), word.endsWithSpace(), word.ruby(), word.color(), word.colorBottom()));
            }
            words = shiftedWords;
        }
        return new LyricsLine(
                shiftedStamp(line.startTimeMs(), shiftMs),
                shiftedStamp(line.endTimeMs(), shiftMs),
                line.text(), words,
                line.agentId(), line.isDuet(), line.isBG(), line.songPart(), line.color(), line.colorBottom());
    }

    private static long shiftedStamp(long stampMs, long shiftMs) {
        return stampMs == LyricsLine.NO_TIME ? LyricsLine.NO_TIME
                : Math.max(0L, stampMs + shiftMs);
    }
}
