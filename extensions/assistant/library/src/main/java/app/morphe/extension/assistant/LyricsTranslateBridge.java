package app.morphe.extension.assistant;

import android.annotation.SuppressLint;
import android.content.Context;
import android.os.Build;

import androidx.annotation.Nullable;

import com.google.android.gms.tasks.Tasks;
import com.google.mlkit.common.internal.CommonComponentRegistrar;
import com.google.mlkit.common.sdkinternal.MlKitContext;
import com.google.mlkit.common.model.DownloadConditions;
import com.google.mlkit.nl.translate.NaturalLanguageTranslateRegistrar;
import com.google.mlkit.nl.translate.TranslateLanguage;
import com.google.mlkit.nl.translate.Translation;
import com.google.mlkit.nl.translate.Translator;
import com.google.mlkit.nl.translate.TranslatorOptions;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

import app.morphe.extension.shared.Logger;

/**
 * On-device lyric translation with ML Kit Translate. Free, no API key; the language model
 * (about 35 MB per language) downloads on first use and then works offline.
 *
 * <p>The ML Kit client classes are bundled with the extension, but its native library cannot
 * be: an extension adds no native libraries to the app. Like {@link AssistantLocalModel}, the
 * library is downloaded from the same AAR version the classes were built with, verified by
 * SHA-256, extracted into app-private storage and loaded before ML Kit looks for it in the app.
 *
 * <p>All methods block and must be called off the main thread.
 */
public final class LyricsTranslateBridge {

    private static final String AAR_URL = "https://dl.google.com/android/maven2/"
            + "com/google/mlkit/translate/17.0.3/translate-17.0.3.aar";
    /** SHA-256 of jni/arm64-v8a/libtranslate_jni.so inside the AAR above. */
    private static final String ARM64_SO_SHA256 =
            "35b3d0366291347e3f25e80e809ee398d716aea49cd03278007fedd526a1496f";
    private static final String LIBRARY_NAME = "libtranslate_jni.so";
    private static final String DIRECTORY = "mlkit_translate";

    private static volatile boolean libraryLoaded;
    private static volatile boolean mlKitInitialized;

    private LyricsTranslateBridge() {
    }

    public static String modelName() {
        return "ML Kit Translate";
    }

    /**
     * Translates every line into {@code targetLanguage} (a language tag such as "ja").
     * The source language is guessed from the script of the lyrics; Latin script is taken
     * as English. Downloads the native library and the language model on first use.
     *
     * @return Translated lines, same size and order as {@code lines}, or null on failure.
     */
    @Nullable
    public static synchronized List<String> translateLines(Context context,
                                                           List<String> lines,
                                                           String targetLanguage) {
        try {
            Context appContext = context.getApplicationContext();
            String target = TranslateLanguage.fromLanguageTag(
                    targetLanguage.toLowerCase(Locale.ROOT));
            if (target == null) {
                return null;
            }
            String source = detectSourceLanguage(lines, target);
            if (source == null || source.equals(target)) {
                return null;
            }
            fixResourceIds(appContext);
            ensureLibrary(appContext);
            ensureMlKit(appContext);

            TranslatorOptions options = new TranslatorOptions.Builder()
                    .setSourceLanguage(source)
                    .setTargetLanguage(target)
                    .build();
            try (Translator translator = Translation.getClient(options)) {
                // No Wi-Fi condition: enabling this provider is the user's opt-in, and the
                // model is needed before anything can be shown.
                Tasks.await(translator.downloadModelIfNeeded(
                        new DownloadConditions.Builder().build()));
                List<String> out = new ArrayList<>(lines.size());
                for (String line : lines) {
                    if (line == null || line.trim().isEmpty()) {
                        out.add(line == null ? "" : line);
                    } else {
                        out.add(Tasks.await(translator.translate(line)));
                    }
                }
                return out;
            }
        } catch (Throwable ex) {
            Logger.printException(() -> "ML Kit translation failed", ex);
            return null;
        }
    }

    /**
     * Script-based source guess, mirroring the lyrics language detector: kana is Japanese,
     * hangul Korean, han Chinese, Cyrillic Russian, Arabic Arabic, Devanagari Hindi, Thai
     * Thai, Greek Greek, Hebrew Hebrew, and anything else Latin is taken as English.
     */
    @Nullable
    private static String detectSourceLanguage(List<String> lines, String target) {
        int kana = 0, hangul = 0, han = 0, cyrillic = 0, arabic = 0;
        int devanagari = 0, thai = 0, greek = 0, hebrew = 0, latin = 0;
        for (String line : lines) {
            if (line == null) continue;
            for (int i = 0; i < line.length(); i++) {
                char c = line.charAt(i);
                if (c >= 0x3040 && c <= 0x30FF) kana++;
                else if (c >= 0xAC00 && c <= 0xD7AF) hangul++;
                else if (c >= 0x4E00 && c <= 0x9FFF) han++;
                else if (c >= 0x0400 && c <= 0x04FF) cyrillic++;
                else if (c >= 0x0600 && c <= 0x06FF) arabic++;
                else if (c >= 0x0900 && c <= 0x097F) devanagari++;
                else if (c >= 0x0E00 && c <= 0x0E7F) thai++;
                else if (c >= 0x0370 && c <= 0x03FF) greek++;
                else if (c >= 0x0590 && c <= 0x05FF) hebrew++;
                else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                        || (c >= 0x00C0 && c <= 0x024F)) latin++;
            }
        }
        if (kana >= 2) return TranslateLanguage.JAPANESE;
        if (hangul > 0) return TranslateLanguage.KOREAN;
        if (han > 0) return TranslateLanguage.CHINESE;
        if (cyrillic > 0) return TranslateLanguage.RUSSIAN;
        if (arabic > 0) return TranslateLanguage.ARABIC;
        if (devanagari > 0) return TranslateLanguage.HINDI;
        if (thai > 0) return TranslateLanguage.THAI;
        if (greek > 0) return TranslateLanguage.GREEK;
        if (hebrew > 0) return TranslateLanguage.HEBREW;
        if (latin > 0) return TranslateLanguage.ENGLISH;
        return null;
    }

    /**
     * ML Kit reads its model metadata through the resource IDs compiled into its R class
     * when the extension was built. Those IDs do not match the patched app, where the
     * lyrics patch copies the same raw/xml resources in under new IDs, so the metadata
     * lookup fails and no model ever downloads. Point the R fields (and the copy the
     * metadata reader caches in its static initializer) at the app's IDs, found by name.
     */
    private static void fixResourceIds(Context context) {
        try {
            android.content.res.Resources resources = context.getResources();
            String packageName = context.getPackageName();
            int metadataId = resources.getIdentifier(
                    "translate_models_metadata", "raw", packageName);
            int defaultsId = resources.getIdentifier(
                    "rapid_response_client_defaults", "xml", packageName);
            if (metadataId != 0) {
                setStaticInt("com.google.mlkit.nl.translate.R$raw",
                        "translate_models_metadata", metadataId);
                setStaticInt("com.google.mlkit.nl.translate.internal.zzt",
                        "zza", metadataId);
            }
            if (defaultsId != 0) {
                setStaticInt("com.google.mlkit.nl.translate.R$xml",
                        "rapid_response_client_defaults", defaultsId);
            }
        } catch (Throwable ex) {
            Logger.printException(() -> "ML Kit resource id fix failed", ex);
        }
    }

    private static void setStaticInt(String className, String fieldName, int value)
            throws Exception {
        Class<?> clazz = Class.forName(className);
        java.lang.reflect.Field field = clazz.getDeclaredField(fieldName);
        field.setAccessible(true);
        try {
            field.setInt(null, value);
            return;
        } catch (IllegalAccessException ignored) {
            // Static final: write through Unsafe instead.
        }
        Class<?> unsafeClass = Class.forName("sun.misc.Unsafe");
        java.lang.reflect.Field theUnsafe = unsafeClass.getDeclaredField("theUnsafe");
        theUnsafe.setAccessible(true);
        Object unsafe = theUnsafe.get(null);
        Object base = unsafeClass.getMethod("staticFieldBase", java.lang.reflect.Field.class)
                .invoke(unsafe, field);
        long offset = (Long) unsafeClass
                .getMethod("staticFieldOffset", java.lang.reflect.Field.class)
                .invoke(unsafe, field);
        unsafeClass.getMethod("putInt", Object.class, long.class, int.class)
                .invoke(unsafe, base, offset, value);
    }

    private static void ensureMlKit(Context context) {
        if (!mlKitInitialized) {
            // The patched app has no ML Kit component discovery service for this registrar,
            // so both registrars are named here (and in AssistantModel, whichever runs first).
            MlKitContext.initializeIfNeeded(context, Arrays.asList(
                    new CommonComponentRegistrar(),
                    new NaturalLanguageTranslateRegistrar()));
            mlKitInitialized = true;
        }
    }

    @SuppressLint("UnsafeDynamicallyLoadedCode")
    private static void ensureLibrary(Context context) throws Exception {
        if (libraryLoaded) {
            return;
        }
        File directory = new File(context.getNoBackupFilesDir(), DIRECTORY);
        File library = new File(directory, LIBRARY_NAME);
        if (!library.isFile() || !ARM64_SO_SHA256.equals(sha256(library))) {
            downloadLibrary(directory, library);
        }
        // Loaded by path first, ML Kit then finds it already loaded instead of looking
        // in the app's native library directory, where an extension cannot put it.
        System.load(library.getPath());
        libraryLoaded = true;
    }

    private static void downloadLibrary(File directory, File library) throws Exception {
        String abi = Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "arm64-v8a";
        String entryName = "jni/" + abi + "/" + LIBRARY_NAME;
        if (!directory.isDirectory() && !directory.mkdirs()) {
            throw new IllegalStateException("Cannot create " + directory);
        }
        File temporary = new File(directory, LIBRARY_NAME + ".tmp");
        HttpURLConnection connection = (HttpURLConnection) new URL(AAR_URL).openConnection();
        connection.setConnectTimeout(15_000);
        connection.setReadTimeout(60_000);
        try (InputStream input = connection.getInputStream();
             ZipInputStream zip = new ZipInputStream(input)) {
            ZipEntry entry;
            boolean found = false;
            while ((entry = zip.getNextEntry()) != null) {
                if (entryName.equals(entry.getName())) {
                    try (FileOutputStream output = new FileOutputStream(temporary)) {
                        byte[] buffer = new byte[64 * 1024];
                        int read;
                        while ((read = zip.read(buffer)) >= 0) {
                            output.write(buffer, 0, read);
                        }
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw new IllegalStateException("No " + entryName + " in ML Kit AAR");
            }
        } finally {
            connection.disconnect();
        }
        if ("arm64-v8a".equals(abi) && !ARM64_SO_SHA256.equals(sha256(temporary))) {
            //noinspection ResultOfMethodCallIgnored
            temporary.delete();
            throw new IllegalStateException("ML Kit native library checksum mismatch");
        }
        if (!temporary.renameTo(library)) {
            throw new IllegalStateException("Cannot install ML Kit native library");
        }
        // Read-only, as Android requires for libraries loaded from app storage on newer versions.
        //noinspection ResultOfMethodCallIgnored
        library.setReadOnly();
    }

    private static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream input = new java.io.FileInputStream(file)) {
            byte[] buffer = new byte[64 * 1024];
            int read;
            while ((read = input.read(buffer)) >= 0) {
                digest.update(buffer, 0, read);
            }
        }
        StringBuilder hex = new StringBuilder();
        for (byte b : digest.digest()) {
            hex.append(String.format(Locale.ROOT, "%02x", b));
        }
        return hex.toString();
    }
}
