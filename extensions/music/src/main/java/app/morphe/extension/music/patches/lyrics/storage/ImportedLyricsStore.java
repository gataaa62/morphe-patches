/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches/pull/6183
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.storage;

import android.content.Context;
import android.net.Uri;

import androidx.annotation.Nullable;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

import app.morphe.extension.music.patches.lyrics.LyricsDirectories;
import app.morphe.extension.music.patches.lyrics.LyricsMatch;
import app.morphe.extension.music.patches.lyrics.model.Lyrics;
import app.morphe.extension.music.patches.lyrics.model.TrackInfo;
import app.morphe.extension.music.patches.lyrics.parsers.TTMLParser;
import app.morphe.extension.shared.Logger;
import app.morphe.extension.shared.Utils;

/**
 * TTML files the user imported, one per video id. The file is kept as it was picked and parsed
 * again on every load, so parser fixes apply to files imported earlier.
 */
public final class ImportedLyricsStore {

    public static final String PROVIDER_NAME = "Imported";

    private static final String EXTENSION = ".ttml";
    private static final String BOM = "\uFEFF";
    private static final long MAX_TTML_BYTES = 8L * 1024 * 1024;

    private ImportedLyricsStore() {
    }

    /**
     * Reads and parses the file, and keeps it for the video id if it holds lyrics. Replaces a
     * file imported earlier for the same video id. Blocks on file IO.
     *
     * @return The parsed lyrics, or null if the file could not be read or has no lyrics.
     */
    @Nullable
    public static Lyrics importFile(String videoId, Uri uri, TrackInfo track) {
        Utils.verifyOffMainThread();
        Context context = Utils.getContext();
        if (context == null || !isSafeVideoId(videoId)) {
            return null;
        }

        try (InputStream in = context.getContentResolver().openInputStream(uri)) {
            if (in == null) {
                Logger.printInfo(() -> "Could not open the TTML file: " + uri);
                return null;
            }
            return importTtml(videoId, readFully(in), track);
        } catch (Exception ex) {
            Logger.printException(() -> "importFile failure", ex);
            return null;
        }
    }

    /**
     * Parses TTML text the user pasted, and keeps it for the video id if it holds lyrics.
     * Replaces lyrics imported earlier for the same video id. Blocks on file IO.
     *
     * @return The parsed lyrics, or null if the text is empty, too large or has no lyrics.
     */
    @Nullable
    public static Lyrics importText(String videoId, @Nullable String text, TrackInfo track) {
        Utils.verifyOffMainThread();
        if (!isSafeVideoId(videoId) || text == null) {
            return null;
        }
        try {
            return importTtml(videoId, text, track);
        } catch (Exception ex) {
            Logger.printException(() -> "importText failure", ex);
            return null;
        }
    }

    /** Shared tail of the file and text imports: validate, then keep the TTML as given. */
    @Nullable
    private static Lyrics importTtml(String videoId, String text, TrackInfo track)
            throws IOException {
        // Pasted text often carries surrounding whitespace, which the XML parser rejects
        // before the root element, so the trimmed text is what gets parsed and kept.
        String ttml = stripBom(text).trim();
        if (ttml.isEmpty()
                || ttml.getBytes(StandardCharsets.UTF_8).length > MAX_TTML_BYTES) {
            Logger.printInfo(() -> "The TTML text is empty or too large");
            return null;
        }
        Lyrics parsed = parse(ttml);
        if (parsed == null || !LyricsMatch.isValidLyrics(parsed, track)) {
            Logger.printInfo(() -> "The TTML text has no usable lyrics");
            return null;
        }

        File file = fileFor(videoId);
        if (file == null) {
            Logger.printInfo(() -> "The imported lyrics directory is not available");
            return null;
        }
        writeAtomically(file, ttml);
        return parsed;
    }

    /**
     * Blocks on file IO.
     *
     * @return The TTML text imported for the video id, or null if there is none. Lets the
     *         paste dialog start from the lyrics already imported, so they can be edited.
     */
    @Nullable
    public static String loadText(@Nullable String videoId) {
        if (!isSafeVideoId(videoId)) {
            return null;
        }
        File file = fileFor(videoId);
        if (file == null || !file.isFile() || file.length() > MAX_TTML_BYTES) {
            return null;
        }
        try {
            return stripBom(new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8));
        } catch (Exception ex) {
            Logger.printException(() -> "loadText failure", ex);
            return null;
        }
    }

    /**
     * Blocks on file IO.
     *
     * @return The lyrics imported for the video id, or null if there are none.
     */
    @Nullable
    public static Lyrics load(@Nullable String videoId) {
        if (!isSafeVideoId(videoId)) {
            return null;
        }
        File file = fileFor(videoId);
        if (file == null || !file.isFile() || file.length() > MAX_TTML_BYTES) {
            return null;
        }
        try {
            return parse(stripBom(new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8)));
        } catch (Exception ex) {
            Logger.printException(() -> "load failure", ex);
            return null;
        }
    }

    /** Removes the single imported slot of a video id. Blocks on file IO. */
    public static boolean delete(@Nullable String videoId) {
        if (!isSafeVideoId(videoId)) {
            return false;
        }
        File file = fileFor(videoId);
        return file != null && file.isFile() && file.delete();
    }

    @Nullable
    private static Lyrics parse(String ttml) {
        Lyrics lyrics = TTMLParser.ttmlToLyrics(ttml, PROVIDER_NAME, null);
        return lyrics == null || lyrics.isEmpty() ? null : lyrics;
    }

    /** Callers check the video id with {@link #isSafeVideoId} first. */
    @Nullable
    private static File fileFor(String videoId) {
        File directory = LyricsDirectories.directory(LyricsDirectories.IMPORTED);
        return directory == null ? null : new File(directory, videoId + EXTENSION);
    }

    /** Whether the video id is usable as a file name inside the imported directory. */
    private static boolean isSafeVideoId(@Nullable String videoId) {
        return videoId != null && !videoId.isEmpty()
                && videoId.indexOf('/') < 0 && videoId.indexOf('\\') < 0
                && !videoId.equals(".") && !videoId.equals("..");
    }

    private static String stripBom(String text) {
        return text.startsWith(BOM) ? text.substring(BOM.length()) : text;
    }

    private static String readFully(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int total = 0;
        int read;
        while ((read = in.read(buffer)) != -1) {
            total += read;
            if (total > MAX_TTML_BYTES) {
                throw new IOException("The TTML file is too large");
            }
            out.write(buffer, 0, read);
        }
        return out.toString(StandardCharsets.UTF_8.name());
    }

    private static void writeAtomically(File target, String ttml) throws IOException {
        File temporary = new File(target.getParentFile(), target.getName() + ".tmp");
        try {
            try (FileOutputStream out = new FileOutputStream(temporary)) {
                out.write(ttml.getBytes(StandardCharsets.UTF_8));
            }
            try {
                Files.move(temporary.toPath(), target.toPath(),
                        StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException ex) {
                Files.move(temporary.toPath(), target.toPath(),
                        StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            if (temporary.exists()) {
                Utils.deleteQuietly(temporary);
            }
        }
    }
}
