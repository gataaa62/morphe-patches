/*
 * Copyright 2026 Morphe.
 * https://github.com/MorpheApp/morphe-patches/pull/6183
 *
 * See the included NOTICE file for GPLv3 Section 7 terms that apply to this code.
 */

package app.morphe.extension.music.patches.lyrics.ui;

import android.app.Activity;
import android.app.Fragment;
import android.app.FragmentManager;
import android.app.FragmentTransaction;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;

import androidx.annotation.Nullable;

import app.morphe.extension.shared.Logger;
import app.morphe.extension.shared.Utils;

/**
 * Opens the system file picker for a TTML file, either to read one in or to write one out.
 * A headless fragment receives the result, since the lyrics panel is not an activity.
 */
@SuppressWarnings("deprecation")
public final class TTMLFilePicker extends Fragment {

    public interface Callback {
        /**
         * Called on the main thread.
         *
         * @param uri The picked file, or the file to write to when creating, or null if the
         *            user backed out.
         */
        void onFilePicked(@Nullable Uri uri);
    }

    private static final int REQUEST_CODE = 0x77AE;
    private static final String FRAGMENT_TAG = "MorpheTTMLFilePicker";

    /**
     * Android has no MIME type for TTML files, so most file managers report them as XML or as
     * plain bytes.
     */
    private static final String[] MIME_TYPES = {
            "application/ttml+xml",
            "application/xml",
            "text/xml",
            "application/octet-stream"
    };

    @Nullable
    private Callback callback;

    /** Whether the picker creates a document to write to instead of opening one to read. */
    private boolean creating;

    /** Suggested file name for a created document, extension included. */
    @Nullable
    private String createFileName;

    static void pick(Callback callback) {
        launch(callback, false, null);
    }

    /**
     * Opens the system create-document picker so the user chooses where the TTML goes.
     *
     * @param suggestedFileName File name offered to the user, {@code .ttml} extension included.
     */
    static void create(String suggestedFileName, Callback callback) {
        launch(callback, true, suggestedFileName);
    }

    private static void launch(Callback callback, boolean creating,
                               @Nullable String createFileName) {
        try {
            Activity activity = Utils.getActivity();
            if (activity == null || activity.isFinishing()) {
                Logger.printDebug(() -> "No activity to open the TTML file picker from");
                return;
            }

            FragmentManager manager = activity.getFragmentManager();
            TTMLFilePicker picker = new TTMLFilePicker();
            picker.callback = callback;
            picker.creating = creating;
            picker.createFileName = createFileName;
            FragmentTransaction transaction = manager.beginTransaction();
            Fragment existing = manager.findFragmentByTag(FRAGMENT_TAG);
            if (existing != null) {
                transaction.remove(existing);
            }
            transaction.add(picker, FRAGMENT_TAG).commitAllowingStateLoss();
        } catch (Exception ex) {
            Logger.printException(() -> "pick failure", ex);
        }
    }

    @Override
    public void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (callback == null) {
            // Restored after the activity was recreated: whoever asked for the file is gone.
            remove();
            return;
        }

        try {
            Intent intent;
            if (creating) {
                intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                // The TTML type, not text/xml, so the picker does not append a .xml
                // extension to a name that already ends in .ttml.
                intent.setType("application/ttml+xml");
                if (createFileName != null && !createFileName.isEmpty()) {
                    intent.putExtra(Intent.EXTRA_TITLE, createFileName);
                }
            } else {
                intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("*/*");
                intent.putExtra(Intent.EXTRA_MIME_TYPES, MIME_TYPES);
            }
            startActivityForResult(intent, REQUEST_CODE);
        } catch (Exception ex) {
            Logger.printException(() -> "Could not open the TTML file picker", ex);
            callback = null;
            remove();
        }
    }

    @Override
    public void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQUEST_CODE) {
            return;
        }

        Callback picked = callback;
        callback = null;
        remove();
        if (picked != null) {
            picked.onFilePicked(resultCode == Activity.RESULT_OK && data != null
                    ? data.getData()
                    : null);
        }
    }

    private void remove() {
        try {
            FragmentManager manager = getFragmentManager();
            if (manager != null && isAdded()) {
                manager.beginTransaction().remove(this).commitAllowingStateLoss();
            }
        } catch (Exception ex) {
            Logger.printException(() -> "remove failure", ex);
        }
    }
}
