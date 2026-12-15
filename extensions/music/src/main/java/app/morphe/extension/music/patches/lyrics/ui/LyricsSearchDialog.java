/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.ui;

import static app.morphe.extension.shared.StringRef.str;

import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.net.Uri;
import android.text.InputType;
import android.view.Gravity;
import android.view.Window;
import android.view.WindowManager;
import android.widget.AutoCompleteTextView;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import androidx.annotation.Nullable;

import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;

import app.morphe.extension.music.patches.lyrics.LyricsManager;
import app.morphe.extension.music.patches.lyrics.derive.QuickLRCClient;
import app.morphe.extension.music.patches.lyrics.derive.SectionDetector;
import app.morphe.extension.music.patches.lyrics.model.Lyrics;
import app.morphe.extension.music.patches.lyrics.model.TrackInfo;
import app.morphe.extension.music.patches.lyrics.requests.LyricsRequests;
import app.morphe.extension.music.patches.lyrics.storage.ImportedLyricsStore;
import app.morphe.extension.music.settings.preference.ThemedInput;
import app.morphe.extension.music.shared.VideoInformation;
import app.morphe.extension.shared.Logger;
import app.morphe.extension.shared.ResourceUtils;
import app.morphe.extension.shared.Utils;
import app.morphe.extension.shared.settings.BaseSettings;
import app.morphe.extension.shared.theme.ThemeUtils;
import app.morphe.extension.shared.ui.CustomDialog;
import app.morphe.extension.shared.ui.Dim;
import app.morphe.extension.shared.ui.SheetBottomDialog;
import app.morphe.extension.shared.ui.SheetBottomDialog.SlideDialog;

/**
 * The dialog opened by long-pressing the refresh button. It edits the search terms and can
 * either hand them to the enabled providers or open them as a Google web search, or import a
 * TTML file for the playing song, so it lives on its own rather than as another block inside the
 * panel view.
 */
final class LyricsSearchDialog {

    /**
     * The panel operations the dialog reaches back for, since the transcribe and section buttons
     * act on the panel's current lyrics and transcription state rather than on the dialog itself.
     */
    interface Callbacks {
        Lyrics getCurrentLyrics();

        TrackInfo getCurrentTrack();

        Lyrics getPendingAlignment();

        void applyPendingAlignment();

        void cancelTranscription(boolean announce);

        void startTranscription(@Nullable String lyricsText);

        void setDialogAlignButton(TextView button);

        void setDialogSectionButton(TextView button);

        void updateSectionButton();

        void onSearchDialogDismiss();

        void toastError(String message);

        void onConfirmSearch(String title, String artist, boolean defaultTerms);
    }

    private LyricsSearchDialog() {
    }

    @SuppressWarnings("deprecation")
    static void show(Context context, LyricsManager manager, Callbacks callbacks) {
        TrackInfo track = manager.getCurrentTrack();
        if (track == null || context == null) {
            return;
        }
        // Opens without searchable providers too, so a TTML file can still be imported.
        final boolean canSearch = manager.hasSearchProviders();

        AutoCompleteTextView titleInput = LyricsSearchUI.createSearchInput(context,
                str("morphe_music_lyrics_search_title_hint"));
        AutoCompleteTextView artistInput = LyricsSearchUI.createSearchInput(context,
                str("morphe_music_lyrics_search_artist_hint"));

        String rawTitle = manager.getCurrentRawTitle();
        String rawArtist = manager.getCurrentRawArtist();
        String defaultTitle = rawTitle != null && !rawTitle.trim().isEmpty()
                ? rawTitle.trim() : track.title();
        String defaultArtist = rawArtist != null && !rawArtist.trim().isEmpty()
                ? rawArtist.trim() : track.artist();
        String[] remembered = manager.rememberedSearchTerms();
        String initialTitle = remembered != null && remembered[0] != null
                ? remembered[0] : defaultTitle;
        String initialArtist = remembered != null && remembered[1] != null
                ? remembered[1] : defaultArtist;
        titleInput.setText(initialTitle);
        titleInput.setSelection(initialTitle.length());
        artistInput.setText(initialArtist);
        artistInput.setSelection(initialArtist.length());

        LinearLayout content = new LinearLayout(context);
        content.setOrientation(LinearLayout.VERTICAL);
        content.addView(titleInput, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT));
        LinearLayout.LayoutParams artistParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        artistParams.topMargin = Dim.dp8;
        content.addView(artistInput, artistParams);

        // Opens the terms as a Google web search, so the user can hunt for lyrics no provider found.
        Button googleButton = CustomDialog.createButton(context, str("morphe_music_lyrics_search_google"), null);
        addTallButton(content, googleButton);
        googleButton.setOnClickListener(view -> {
            String title = titleInput.getText().toString().trim();
            String artist = artistInput.getText().toString().trim();
            if (title.isEmpty() || artist.isEmpty()) {
                Utils.showToastShort(str("morphe_music_lyrics_search_empty"));
                return;
            }
            Utils.openLink("https://www.google.com/search?q="
                    + Uri.encode(title + " by " + artist + " lyrics"));
        });

        final SlideDialog[] dialogRef = new SlideDialog[1];

        // Imported lyrics are kept by video id and shown before any provider on later loads.
        final String importVideoId = VideoInformation.getVideoId();
        if (!importVideoId.isEmpty()) {
            Button importButton = CustomDialog.createButton(context, str("morphe_music_lyrics_import_ttml"), null);
            addTallButton(content, importButton);
            importButton.setOnClickListener(view -> TTMLFilePicker.pick(
                    uri -> importTtml(manager, track, importVideoId, uri, dialogRef)));
            importButton.setOnLongClickListener(view -> {
                manager.clearImported(importVideoId, cleared -> {
                    if (!cleared) {
                        Utils.showToastShort(str("morphe_music_lyrics_import_ttml_clear_failed"));
                        return;
                    }
                    Utils.showToastShort(str("morphe_music_lyrics_import_ttml_cleared"));
                    SlideDialog dialog = dialogRef[0];
                    if (dialog != null) {
                        dialog.dismissImmediately();
                    }
                });
                return true;
            });

            // Same import slot as the file button, for TTML pasted as text instead.
            Button pasteButton = CustomDialog.createButton(context,
                    str("morphe_music_lyrics_import_ttml_text"), null);
            addTallButton(content, pasteButton);
            pasteButton.setOnClickListener(view ->
                    showPasteDialog(context, manager, track, importVideoId, dialogRef));

            // Writes the imported TTML back out to a file the user picks, so lyrics that
            // arrived by paste (or were edited in place) can be kept outside the app.
            Button exportButton = CustomDialog.createButton(context,
                    str("morphe_music_lyrics_export_ttml"), null);
            addTallButton(content, exportButton);
            exportButton.setOnClickListener(view ->
                    exportTtml(track, importVideoId));
        }

        // Sits with the terms rather than in the button row, which this dialog leaves empty: it
        // reuses the same two fields rather than searching on its own. Read at open time, so the
        // button follows the key on disk rather than whatever was there when the class loaded.
        // Transcribe needs a video id to align against.
        if (canSearch && QuickLRCClient.isConfigured()
                && !VideoInformation.getVideoId().isEmpty()) {
            Button transcribeButton = CustomDialog.createButton(context, "", null);
            addTallButton(content, transcribeButton);

            Lyrics pendingAlignment = callbacks.getPendingAlignment();
            transcribeButton.setText(pendingAlignment != null
                    ? str("morphe_music_lyrics_transcribe_apply_align")
                    : QuickLRCClient.isRunning()
                      ? str("morphe_music_lyrics_transcribe_aligning")
                      : str("morphe_music_lyrics_transcribe_align"));
            callbacks.setDialogAlignButton(transcribeButton);

            transcribeButton.setOnClickListener(view -> {
                if (pendingAlignment != null) {
                    callbacks.applyPendingAlignment();
                    if (dialogRef[0] != null) dialogRef[0].dismissImmediately();
                    return;
                }
                if (QuickLRCClient.isRunning()) {
                    callbacks.cancelTranscription(true);
                    return;
                }
                Lyrics current = callbacks.getCurrentLyrics();
                String text = null;
                if (current != null && !current.isEmpty() && current != Lyrics.NOT_FOUND) {
                    StringBuilder joined = createJoined(current, callbacks.getCurrentTrack());
                    text = joined.toString();
                }
                if (text == null || text.trim().isEmpty()) {
                    Utils.showToastShort(str("morphe_music_lyrics_transcribe_no_text"));
                    text = null;
                }
                callbacks.startTranscription(text);
            });
        }

        // Lets the user detect sections when automatic detection missed them or was off when the track loaded.
        if (canSearch && SectionDetector.isEnabled()
                && SectionDetector.needsDetection(callbacks.getCurrentLyrics())) {
            Button sectionButton = CustomDialog.createButton(context, "", null);
            addTallButton(content, sectionButton);

            callbacks.setDialogSectionButton(sectionButton);
            callbacks.updateSectionButton();

            sectionButton.setOnClickListener(view -> {
                if (manager.hasPendingSections()) {
                    manager.applyPendingSections();
                    if (dialogRef[0] != null) dialogRef[0].dismissImmediately();
                } else {
                    Lyrics current = callbacks.getCurrentLyrics();
                    if (current == null || current.isEmpty() || current == Lyrics.NOT_FOUND) {
                        Utils.showToastShort(str("morphe_music_lyrics_ai_section_no_text"));
                    } else {
                        manager.requestSectionDetection();
                    }
                }
            });
        }

        LinearLayout sheet = SheetBottomDialog.createMainLayout(context);
        sheet.setPadding(Dim.dp(20), 0, Dim.dp(20), Dim.dp(16));
        sheet.addView(SheetBottomDialog.createTitle(context,
                str("morphe_music_lyrics_search_dialog_title")));
        SlideDialog dialog = SheetBottomDialog.createSlideDialog(context, sheet);
        dialogRef[0] = dialog;
        dialog.setOnDismissListener(d -> {
            dialogRef[0] = null;
            callbacks.onSearchDialogDismiss();
        });

        Button okButton = pillButton(context,
                ResourceUtils.getSystemStringByLocale("ok",
                        BaseSettings.MORPHE_LANGUAGE.get().getLocale()),
                ThemeUtils.getOkButtonTextColor(), ThemeUtils.getOkButtonBackgroundColor(),
                () -> {
                    if (!manager.hasSearchProviders()) {
                        Utils.showToastShort(str("morphe_music_lyrics_search_no_providers"));
                        return;
                    }
                    String title = titleInput.getText().toString().trim();
                    String artist = artistInput.getText().toString().trim();
                    if (title.isEmpty() || artist.isEmpty()) {
                        Utils.showToastShort(str("morphe_music_lyrics_search_empty"));
                        return;
                    }
                    boolean defaultTerms = title.equals(defaultTitle)
                            && artist.equals(defaultArtist);
                    callbacks.onConfirmSearch(title, artist, defaultTerms);
                    dialog.dismiss();
                });
        ScrollView scroll = SheetBottomDialog.createCappedScrollView(context, 70);
        scroll.addView(content);
        sheet.addView(scroll);
        LinearLayout actions = new LinearLayout(context);
        actions.setGravity(Gravity.END | Gravity.CENTER_VERTICAL);
        actions.addView(okButton, new LinearLayout.LayoutParams(0, Dim.dp(48), 1));
        LinearLayout.LayoutParams actionsParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        actionsParams.topMargin = Dim.dp(12);
        sheet.addView(actions, actionsParams);

        Window window = dialog.getWindow();
        if (window != null) {
            window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
                    | WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE);
        }
        dialog.show();
        titleInput.requestFocus();

        // One round per dialog, fetched once it is on screen so the first keystroke never
        // waits for MusicBrainz.
        String titleSuggestion = titleInput.getText().toString();
        String artistSuggestion = artistInput.getText().toString();
        Utils.runOnBackgroundThread(() -> {
            List<String> titles = LyricsRequests.MusicBrainzClient.suggestTitles(titleSuggestion);
            List<String> artists = LyricsRequests.MusicBrainzClient.suggestArtists(artistSuggestion);
            Utils.runOnMainThread(() -> {
                if (titles.isEmpty() && artists.isEmpty()) {
                    return;
                }
                if (dialogRef[0] != dialog || !dialog.isShowing()) {
                    return;
                }
                if (!titles.isEmpty()) {
                    LyricsSearchUI.setSuggestionAdapter(context, titleInput, titles);
                }
                if (!artists.isEmpty()) {
                    LyricsSearchUI.setSuggestionAdapter(context, artistInput, artists);
                }
            });
        });
    }

    /**
     * Parses and saves the picked file off the main thread. The file is kept for the song the
     * dialog was opened on, and only shown if that song is still the one playing.
     */
    private static void importTtml(LyricsManager manager, TrackInfo track, String videoId,
                                   @Nullable Uri uri, SlideDialog[] dialogRef) {
        if (uri == null) {
            return;
        }
        Utils.runOnBackgroundThread(() -> {
            Lyrics imported = ImportedLyricsStore.importFile(videoId, uri, track);
            Utils.runOnMainThread(() -> {
                if (imported == null) {
                    Utils.showToastShort(str("morphe_music_lyrics_import_ttml_invalid"));
                    return;
                }
                if (!manager.publishImported(videoId, imported)) {
                    Utils.showToastShort(str("morphe_music_lyrics_import_ttml_stale"));
                    return;
                }
                Utils.showToastShort(str("morphe_music_lyrics_import_ttml_success"));
                SlideDialog dialog = dialogRef[0];
                if (dialog != null) {
                    dialog.dismissImmediately();
                }
            });
        });
    }

    /**
     * The paste counterpart of the file import: a multi-line field for TTML text, starting
     * from the TTML already imported for the song so it can be edited in place. The import
     * button sits in the content rather than in the button row, so a rejected paste keeps
     * the dialog (and the text) open instead of dismissing it.
     */
    private static void showPasteDialog(Context context, LyricsManager manager, TrackInfo track,
                                        String videoId, SlideDialog[] dialogRef) {
        EditText input = CustomDialog.createEditText(context);
        input.setSingleLine(false);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE
                | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        input.setGravity(Gravity.TOP | Gravity.START);
        input.setHint(str("morphe_music_lyrics_import_ttml_text_hint"));

        final CustomDialog[] pasteRef = new CustomDialog[1];
        Button importButton = CustomDialog.createButton(context,
                str("morphe_music_lyrics_import_ttml_text_button"),
                () -> importTtmlText(manager, track, videoId,
                        input.getText().toString(), dialogRef, pasteRef));

        LinearLayout.LayoutParams inputParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Dim.dp(240));
        LinearLayout.LayoutParams buttonParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Dim.dp(48));
        buttonParams.topMargin = Dim.dp12;

        CustomDialog pasteDialog = new CustomDialog.Builder(context)
                .setTitle(str("morphe_music_lyrics_import_ttml_text"))
                .addContent(input, inputParams)
                .addContent(importButton, buttonParams)
                .setCancelButton()
                .build();
        pasteRef[0] = pasteDialog;
        pasteDialog.show();
        input.requestFocus();

        // Prefill off the main thread, and only into a field the user has not typed in yet.
        Utils.runOnBackgroundThread(() -> {
            String existing = ImportedLyricsStore.loadText(videoId);
            if (existing == null || existing.isEmpty()) {
                return;
            }
            Utils.runOnMainThread(() -> {
                if (pasteDialog.getDialog().isShowing()
                        && input.getText().toString().isEmpty()) {
                    input.setText(existing);
                    input.setSelection(0);
                }
            });
        });
    }

    /** The text counterpart of {@link #importTtml}, with the same toasts and closing. */
    private static void importTtmlText(LyricsManager manager, TrackInfo track, String videoId,
                                       String text, SlideDialog[] dialogRef,
                                       CustomDialog[] pasteRef) {
        Utils.runOnBackgroundThread(() -> {
            Lyrics imported = ImportedLyricsStore.importText(videoId, text, track);
            Utils.runOnMainThread(() -> {
                if (imported == null) {
                    Utils.showToastShort(str("morphe_music_lyrics_import_ttml_text_invalid"));
                    return;
                }
                CustomDialog pasteDialog = pasteRef[0];
                if (pasteDialog != null) {
                    pasteDialog.dismiss();
                }
                if (!manager.publishImported(videoId, imported)) {
                    Utils.showToastShort(str("morphe_music_lyrics_import_ttml_text_stale"));
                    return;
                }
                Utils.showToastShort(str("morphe_music_lyrics_import_ttml_text_success"));
                SlideDialog dialog = dialogRef[0];
                if (dialog != null) {
                    dialog.dismissImmediately();
                }
            });
        });
    }

    /**
     * Loads the TTML imported for the song off the main thread, then lets the user pick
     * where it is written. A song with nothing imported only gets a toast, so the button
     * can stay in place instead of appearing once an import exists.
     */
    private static void exportTtml(TrackInfo track, String videoId) {
        Utils.runOnBackgroundThread(() -> {
            String ttml = ImportedLyricsStore.loadText(videoId);
            Utils.runOnMainThread(() -> {
                if (ttml == null || ttml.trim().isEmpty()) {
                    Utils.showToastShort(str("morphe_music_lyrics_export_ttml_none"));
                    return;
                }
                TTMLFilePicker.create(exportFileName(track),
                        uri -> writeExportedTtml(uri, ttml));
            });
        });
    }

    /** Writes the exported TTML to the picked document off the main thread. */
    private static void writeExportedTtml(@Nullable Uri uri, String ttml) {
        if (uri == null) {
            return;
        }
        Utils.runOnBackgroundThread(() -> {
            boolean written = false;
            Context context = Utils.getContext();
            if (context != null) {
                // "wt" truncates a document the user picked over an existing file.
                try (OutputStream out = context.getContentResolver()
                        .openOutputStream(uri, "wt")) {
                    if (out != null) {
                        out.write(ttml.getBytes(StandardCharsets.UTF_8));
                        out.flush();
                        written = true;
                    }
                } catch (Exception ex) {
                    Logger.printException(() -> "Could not export the imported TTML", ex);
                }
            }
            final boolean success = written;
            Utils.runOnMainThread(() -> Utils.showToastShort(str(success
                    ? "morphe_music_lyrics_export_ttml_success"
                    : "morphe_music_lyrics_export_ttml_failed")));
        });
    }

    /**
     * The file name offered in the create-document picker: artist and title with the
     * characters file systems reject replaced, the same way saved lyrics files are named.
     */
    private static String exportFileName(TrackInfo track) {
        String name = (track.artist() + " - " + track.title())
                .replaceAll("[\\\\/:*?\"<>|\\p{Cntrl}]", "_")
                .replaceAll("\\s+", " ")
                .trim();
        // A name of only replaced characters or dots would be hidden or unusable.
        if (name.isEmpty() || name.replaceAll("[._\\- ]", "").isEmpty()) {
            name = "lyrics";
        }
        if (name.length() > 100) {
            name = name.substring(0, 100).trim();
        }
        return name + ".ttml";
    }

    /** Adds a full-width 48dp button below the other search controls. */
    private static void addTallButton(LinearLayout content, Button button) {
        ThemedInput.addButton(content, button);
        button.setMinHeight(Dim.dp(48));
        ((LinearLayout.LayoutParams) button.getLayoutParams()).height = Dim.dp(48);
    }

    /** A 48dp pill action button styled like the playback speed sheet actions. */
    private static Button pillButton(Context context, String label, int textColor,
                                     int background, Runnable action) {
        Button button = new Button(context);
        button.setText(label);
        button.setAllCaps(false);
        button.setTextColor(textColor);
        button.setMinWidth(0);
        button.setMinimumWidth(0);
        button.setMinHeight(0);
        button.setMinimumHeight(0);
        button.setPaddingRelative(Dim.dp(8), 0, Dim.dp(8), 0);
        button.setStateListAnimator(null);
        GradientDrawable shape = new GradientDrawable();
        shape.setCornerRadius(Dim.dp(24));
        shape.setColor(background);
        int ripple = (textColor & 0x00FFFFFF) | 0x29000000;
        button.setBackground(new RippleDrawable(ColorStateList.valueOf(ripple), shape, null));
        button.setOnClickListener(view -> action.run());
        return button;
    }

    private static StringBuilder createJoined(Lyrics current, TrackInfo track) {
        StringBuilder joined = new StringBuilder();
        for (String line : LyricsTextUtils.visibleLines(current, track)) {
            joined.append(line).append('\n');
        }
        return joined;
    }
}
