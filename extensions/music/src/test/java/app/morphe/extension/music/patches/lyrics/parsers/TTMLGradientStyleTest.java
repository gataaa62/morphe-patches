/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.parsers;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import app.morphe.extension.music.patches.lyrics.model.Lyrics;
import app.morphe.extension.music.patches.lyrics.model.LyricsLine;

/**
 * {@code muse:gradient} and {@code <style>} colour resolution in the TTML parser,
 * following the LRCHub2 player's explicit-colour logic.
 */
public class TTMLGradientStyleTest {

    private static final int BLACK = 0xFF000000;
    private static final int WHITE = 0xFFFFFFFF;
    private static final int RED = 0xFFFF0000;
    private static final int BLUE = 0xFF0000FF;

    private static String doc(String head, String body) {
        return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
                + "<tt xmlns=\"http://www.w3.org/ns/ttml\""
                + " xmlns:tts=\"http://www.w3.org/ns/ttml#styling\""
                + " xmlns:ttm=\"http://www.w3.org/ns/ttml#metadata\""
                + " xmlns:muse=\"urn:muse:ttml\">"
                + "<head>" + head + "</head><body><div>" + body + "</div></body></tt>";
    }

    private static Lyrics parse(String head, String body) {
        Lyrics lyrics = TTMLParser.ttmlToLyrics(doc(head, body), "TestProvider", null);
        assertNotNull(lyrics);
        return lyrics;
    }

    private static String span(int beginMs, int endMs, String attrs, String text) {
        return "<span begin=\"00:0" + (beginMs / 1000) + "."
                + String.format("%03d", beginMs % 1000)
                + "\" end=\"00:0" + (endMs / 1000) + "."
                + String.format("%03d", endMs % 1000) + "\" " + attrs + ">"
                + text + "</span>";
    }

    @Test
    public void gradientValueParsesAndInterpolates() {
        TTMLGradient horizontal = TTMLGradient.parse("#000000,#FFFFFF");
        assertNotNull(horizontal);
        assertFalse(horizontal.vertical());
        assertEquals(BLACK, horizontal.colorAt(0.0));
        assertEquals(0xFF808080, horizontal.colorAt(0.5));
        assertEquals(WHITE, horizontal.colorAt(1.0));

        TTMLGradient angled = TTMLGradient.parse("#FF0000,#0000FF,90");
        assertNotNull(angled);
        assertFalse(angled.vertical());

        TTMLGradient vertical = TTMLGradient.parse("#FF0000,#0000FF,0");
        assertNotNull(vertical);
        assertTrue(vertical.vertical());
        assertEquals(RED, vertical.color1());
        assertEquals(BLUE, vertical.color2());

        assertNull(TTMLGradient.parse(null));
        assertNull(TTMLGradient.parse("#FF0000"));
        assertNull(TTMLGradient.parse("nope,#0000FF"));
    }

    @Test
    public void horizontalGradientInterpolatesByWordCentre() {
        // The colouring tool states a white tts:color fallback beside the gradient;
        // the gradient is the colour that shows, as in the LRCHub2 player.
        String attrs = "tts:color=\"#FFFFFF\" muse:gradient=\"#000000,#FFFFFF,90\"";
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\">"
                + span(1000, 1250, attrs, "あ")
                + span(1250, 1500, attrs, "い")
                + span(1500, 1750, attrs, "う")
                + span(1750, 2000, attrs, "え")
                + "</p>";
        LyricsLine line = parse("", body).lines().get(0);
        assertEquals(4, line.words().size());
        // Centres at 1/8, 3/8, 5/8, 7/8 of black to white.
        assertEquals(0xFF202020, line.words().get(0).color());
        assertEquals(0xFF606060, line.words().get(1).color());
        assertEquals(0xFF9F9F9F, line.words().get(2).color());
        assertEquals(0xFFDFDFDF, line.words().get(3).color());
        for (var word : line.words()) {
            assertEquals(0, word.colorBottom());
        }
        assertEquals(0, line.color());
    }

    @Test
    public void verticalGradientSplitsTopAndBottom() {
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\">"
                + span(1000, 1500,
                        "tts:color=\"#FFFFFF\" muse:gradient=\"#FF0000,#0000FF,0\"", "あ")
                + span(1500, 2000, "", "い")
                + "</p>";
        LyricsLine line = parse("", body).lines().get(0);
        assertEquals(RED, line.words().get(0).color());
        assertEquals(BLUE, line.words().get(0).colorBottom());
        assertEquals(0, line.words().get(1).color());
        assertEquals(0, line.words().get(1).colorBottom());
        assertTrue(line.hasColor());
    }

    @Test
    public void explicitColourBeatsAncestorGradient() {
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\""
                + " muse:gradient=\"#000000,#FFFFFF\">"
                + span(1000, 1500, "tts:color=\"#FF0000\"", "あ")
                + span(1500, 2000, "", "い")
                + "</p>";
        LyricsLine line = parse("", body).lines().get(0);
        assertEquals(RED, line.words().get(0).color());
        // The gradient group is only the one word it still touches; a lone character
        // takes the first colour, as in the player.
        assertEquals(BLACK, line.words().get(1).color());
    }

    @Test
    public void gradientUnderExplicitAncestorStaysSuppressed() {
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\" tts:color=\"#FF0000\">"
                + span(1000, 2000, "muse:gradient=\"#0000FF,#00FF00,0\"", "あ")
                + "</p>";
        LyricsLine line = parse("", body).lines().get(0);
        assertEquals(RED, line.words().get(0).color());
        assertEquals(0, line.words().get(0).colorBottom());
        assertEquals(RED, line.color());
    }

    @Test
    public void backgroundGradientInterpolatesSeparately() {
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\">"
                + span(1000, 2000, "", "主")
                + "<span ttm:role=\"x-bg\" begin=\"00:01.000\" end=\"00:02.000\""
                + " muse:gradient=\"#000000,#FFFFFF\">"
                + span(1000, 1500, "", "あ")
                + span(1500, 2000, "", "い")
                + "</span></p>";
        Lyrics lyrics = parse("", body);
        assertEquals(2, lyrics.lines().size());
        LyricsLine bg = lyrics.lines().get(1);
        assertTrue(bg.isBG());
        assertEquals(0xFF404040, bg.words().get(0).color());
        assertEquals(0xFFBFBFBF, bg.words().get(1).color());
        assertEquals(0, lyrics.lines().get(0).words().get(0).color());
    }

    @Test
    public void lineOnlyGradientTakesMidpointOrSplit() {
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\""
                + " muse:gradient=\"#000000,#FFFFFF\">Hello</p>"
                + "<p begin=\"00:02.000\" end=\"00:03.000\""
                + " muse:gradient=\"#FF0000,#0000FF,0\">World</p>";
        Lyrics lyrics = parse("", body);
        assertEquals(0xFF808080, lyrics.lines().get(0).color());
        assertEquals(0, lyrics.lines().get(0).colorBottom());
        assertEquals(RED, lyrics.lines().get(1).color());
        assertEquals(BLUE, lyrics.lines().get(1).colorBottom());
    }

    @Test
    public void styleReferenceGivesColour() {
        String head = "<styling>"
                + "<style xml:id=\"lead\" tts:color=\"#FF0000\"/>"
                + "<style xml:id=\"split\" muse:gradient=\"#FF0000,#0000FF,0\"/>"
                + "</styling>";
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\" style=\"lead\">"
                + span(1000, 1500, "", "あ")
                + span(1500, 2000, "style=\"split\"", "い")
                + "</p>";
        LyricsLine line = parse(head, body).lines().get(0);
        assertEquals(RED, line.color());
        assertEquals(RED, line.words().get(0).color());
        // A style gradient stated under the line's explicit colour is suppressed,
        // the same as a gradient attribute there.
        assertEquals(RED, line.words().get(1).color());
        assertEquals(0, line.words().get(1).colorBottom());
    }

    @Test
    public void styleGradientAndPriorities() {
        String head = "<styling>"
                + "<style xml:id=\"red\" tts:color=\"#FF0000\"/>"
                + "<style xml:id=\"blue\" tts:color=\"#0000FF\"/>"
                + "<style xml:id=\"split\" muse:gradient=\"#FF0000,#0000FF,0\"/>"
                + "<style xml:id=\"alias\" style=\"blue\"/>"
                + "</styling>";
        String body = "<p begin=\"00:01.000\" end=\"00:03.000\" tts:color=\"#00FF00\">"
                // Style beats the ancestor colour.
                + span(1000, 1400, "style=\"red\"", "あ")
                // The element's own tts:color beats its style reference.
                + span(1400, 1800, "style=\"red\" tts:color=\"#0000FF\"", "い")
                // The last referenced style that states a colour wins.
                + span(1800, 2200, "style=\"red blue\"", "う")
                // A style may reference another style.
                + span(2200, 2600, "style=\"alias\"", "え")
                + "</p>"
                + "<p begin=\"00:03.000\" end=\"00:04.000\">"
                + span(3000, 4000, "style=\"split\"", "お")
                + "</p>";
        Lyrics lyrics = parse(head, body);
        LyricsLine line = lyrics.lines().get(0);
        assertEquals(RED, line.words().get(0).color());
        assertEquals(BLUE, line.words().get(1).color());
        assertEquals(BLUE, line.words().get(2).color());
        assertEquals(BLUE, line.words().get(3).color());
        LyricsLine splitLine = lyrics.lines().get(1);
        assertEquals(RED, splitLine.words().get(0).color());
        assertEquals(BLUE, splitLine.words().get(0).colorBottom());
    }

    @Test
    public void colourlessLyricsStayColourless() {
        String body = "<p begin=\"00:01.000\" end=\"00:02.000\">"
                + span(1000, 2000, "", "あ")
                + "</p>";
        LyricsLine line = parse("", body).lines().get(0);
        assertEquals(0, line.color());
        assertEquals(0, line.colorBottom());
        assertEquals(0, line.words().get(0).color());
        assertEquals(0, line.words().get(0).colorBottom());
        assertFalse(line.hasColor());
    }
}
