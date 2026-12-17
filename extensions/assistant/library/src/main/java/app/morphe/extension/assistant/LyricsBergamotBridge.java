package app.morphe.extension.assistant;

import android.annotation.SuppressLint;
import android.content.Context;
import android.os.Build;

import androidx.annotation.Nullable;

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
import java.util.concurrent.CountDownLatch;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

import app.morphe.extension.shared.Logger;
import io.github.yinvoker.foxlet.Foxlet;
import io.github.yinvoker.foxlet.FoxletConfig;
import io.github.yinvoker.foxlet.InstalledModel;
import io.github.yinvoker.foxlet.LanguagePair;
import io.github.yinvoker.foxlet.ModelManager;
import io.github.yinvoker.foxlet.ModelsConfig;
import io.github.yinvoker.foxlet.PreparePolicy;
import io.github.yinvoker.foxlet.TextFormat;
import io.github.yinvoker.foxlet.Translator;
import kotlin.Unit;
import kotlin.coroutines.Continuation;
import kotlin.coroutines.EmptyCoroutineContext;
import kotlin.jvm.functions.Function1;
import kotlinx.coroutines.BuildersKt;
import kotlinx.coroutines.CoroutineScope;
import kotlinx.coroutines.CoroutineScopeKt;
import kotlinx.coroutines.CoroutineStart;
import kotlinx.coroutines.Deferred;
import kotlinx.coroutines.Dispatchers;
import kotlinx.coroutines.JobKt;

/**
 * On-device lyric translation with Bergamot, the Marian engine behind Firefox Translations,
 * through the Foxlet Translate SDK (github.com/yinvoke/foxlet-translate). Free, no API key;
 * each language-pair model (about 20-55 MB) downloads on first use and then works offline.
 *
 * <p>The Foxlet classes are bundled with the extension (libs/foxlet-v0.5.0-classes.jar, the
 * classes.jar of the v0.5.0 release AAR; Foxlet is not published to Maven Central or JitPack),
 * but its native libraries cannot be: an extension adds no native libraries to the app. Like
 * {@link LyricsTranslateBridge}, the libraries are downloaded from the same release AAR the
 * classes came from, verified by SHA-256, extracted into app-private storage and loaded
 * before Foxlet looks for them in the app. Foxlet loads them itself with
 * {@code System.loadLibrary("foxlet")}, which finds the already loaded library.
 *
 * <p>Requires Android 9 (API 28) and arm64-v8a, the only build Foxlet ships; older or other
 * devices return null. All methods block and must be called off the main thread.
 */
public final class LyricsBergamotBridge {

    private static final String AAR_URL = "https://github.com/yinvoke/foxlet-translate/"
            + "releases/download/v0.5.0/foxlet-v0.5.0.aar";
    /** Native libraries in the AAR above, in load order: libfoxlet.so links libc++_shared.so. */
    private static final String[] LIBRARY_NAMES = {"libc++_shared.so", "libfoxlet.so"};
    /** SHA-256 of jni/arm64-v8a/<name> inside the AAR above, same order as LIBRARY_NAMES. */
    private static final String[] LIBRARY_SHA256 = {
            "35e56d209d7f28a79bf1e263cbf1e4bafc5038448dea0a954cba0423a28f0f6b",
            "1327735a8c7c825b066176dfd182d2a52317c43366fa7b8b2cd3a8c823251260",
    };
    private static final String DIRECTORY = "bergamot_foxlet";

    private static volatile boolean librariesLoaded;
    /** Foxlet allows one active client per process; it is kept for the process lifetime. */
    private static volatile Foxlet foxlet;

    private LyricsBergamotBridge() {
    }

    public static String modelName() {
        return "Bergamot (Firefox Translations)";
    }

    /**
     * Translates every line into {@code targetLanguage} (a language tag such as "ja").
     * The source language is guessed from the script of the lyrics; Latin script is taken
     * as English. Mozilla models only pair with English, so other combinations pivot
     * through English with two models. Downloads the native libraries and the language
     * model(s) on first use.
     *
     * @return Translated lines, same size and order as {@code lines}, or null on failure
     *         or when the language pair has no Mozilla model.
     */
    @Nullable
    public static synchronized List<String> translateLines(Context context,
                                                           List<String> lines,
                                                           String targetLanguage) {
        try {
            if (Build.VERSION.SDK_INT < 28
                    || !Arrays.asList(Build.SUPPORTED_ABIS).contains("arm64-v8a")) {
                return null;
            }
            String target = normalizeLanguage(targetLanguage);
            if (target == null) {
                return null;
            }
            String source = detectSourceLanguage(lines);
            if (source == null || source.equals(target)) {
                return null;
            }
            // Blank lines are kept as-is and never sent to the engine.
            List<String> texts = new ArrayList<>(lines.size());
            for (String line : lines) {
                if (line != null && !line.trim().isEmpty()) {
                    texts.add(line);
                }
            }
            if (texts.isEmpty()) {
                return null;
            }

            Context appContext = context.getApplicationContext();
            ensureLibraries(appContext);
            Foxlet client = ensureClient(appContext);
            ModelManager models = client.getModels();
            Translator translator = client.getTranslator();

            List<String> translated;
            if ("en".equals(source) || "en".equals(target)) {
                LanguagePair pair = new LanguagePair(source, target);
                if (await(cont -> models.findBundled(pair, cont)) == null) {
                    return null;
                }
                InstalledModel model = prepare(models, pair);
                translated = await(cont -> translator.translate(
                        texts, model, TextFormat.Plain, cont));
            } else {
                // No direct Mozilla model: pivot through English. Foxlet keeps both
                // models resident for the pivot call.
                LanguagePair firstPair = new LanguagePair(source, "en");
                LanguagePair secondPair = new LanguagePair("en", target);
                if (await(cont -> models.findBundled(firstPair, cont)) == null
                        || await(cont -> models.findBundled(secondPair, cont)) == null) {
                    return null;
                }
                InstalledModel first = prepare(models, firstPair);
                InstalledModel second = prepare(models, secondPair);
                translated = await(cont -> translator.translatePivot(
                        texts, first, second, TextFormat.Plain, cont));
            }
            if (translated == null || translated.size() != texts.size()) {
                return null;
            }

            List<String> out = new ArrayList<>(lines.size());
            int index = 0;
            for (String line : lines) {
                if (line == null || line.trim().isEmpty()) {
                    out.add(line == null ? "" : line);
                } else {
                    String result = translated.get(index++);
                    out.add(result == null ? line : result);
                }
            }
            return out;
        } catch (Throwable ex) {
            Logger.printInfo(() -> "Bergamot translation failed: " + ex);
            return null;
        }
    }

    /**
     * Foxlet language code for a tag such as "ja" or "zh-TW". Mozilla models use plain
     * primary subtags except Chinese, which is zh-Hans / zh-Hant; Foxlet does not map
     * "zh" itself, so it is resolved here.
     */
    @Nullable
    private static String normalizeLanguage(String targetLanguage) {
        if (targetLanguage == null) {
            return null;
        }
        String tag = targetLanguage.trim().toLowerCase(Locale.ROOT).replace('_', '-');
        if (tag.startsWith("zh")) {
            return (tag.contains("hant") || tag.contains("-tw") || tag.contains("-hk")
                    || tag.contains("-mo")) ? "zh-Hant" : "zh-Hans";
        }
        String primary = tag.split("-")[0];
        return primary.length() >= 2 && primary.length() <= 3 ? primary : null;
    }

    /**
     * Script-based source guess, mirroring {@link LyricsTranslateBridge} for the scripts
     * Mozilla models cover: kana is Japanese, hangul Korean, han Chinese (Simplified),
     * Cyrillic Russian, Arabic Arabic, and Latin is taken as English. Anything else is
     * unsupported and returns null.
     */
    @Nullable
    private static String detectSourceLanguage(List<String> lines) {
        int kana = 0, hangul = 0, han = 0, cyrillic = 0, arabic = 0, latin = 0;
        for (String line : lines) {
            if (line == null) continue;
            for (int i = 0; i < line.length(); i++) {
                char c = line.charAt(i);
                if (c >= 0x3040 && c <= 0x30FF) kana++;
                else if (c >= 0xAC00 && c <= 0xD7AF) hangul++;
                else if (c >= 0x4E00 && c <= 0x9FFF) han++;
                else if (c >= 0x0400 && c <= 0x04FF) cyrillic++;
                else if (c >= 0x0600 && c <= 0x06FF) arabic++;
                else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                        || (c >= 0x00C0 && c <= 0x024F)) latin++;
            }
        }
        if (kana >= 2) return "ja";
        if (hangul > 0) return "ko";
        if (han > 0) return "zh-Hans";
        if (cyrillic > 0) return "ru";
        if (arabic > 0) return "ar";
        if (latin > 0) return "en";
        return null;
    }

    /** Downloads the model for {@code pair} if it is not installed yet. */
    private static InstalledModel prepare(ModelManager models, LanguagePair pair) throws Exception {
        // The Kotlin default arguments are synthetic and not callable from Java, so the
        // defaults are spelled out: local model if installed, else download the bundled
        // version, with the default download options and no progress callback.
        return await(cont -> models.prepare(pair, PreparePolicy.LocalOrBundled,
                new ModelsConfig().getDownloadOptions(), progress -> Unit.INSTANCE, cont));
    }

    private static Foxlet ensureClient(Context context) throws Exception {
        Foxlet client = foxlet;
        if (client == null) {
            // Default config: models under noBackupFilesDir/translation-models, Mozilla source.
            client = await(cont -> Foxlet.Companion.create(context, new FoxletConfig(), cont));
            foxlet = client;
        }
        return client;
    }

    /**
     * Runs a Kotlin suspend function and blocks for its result. The call is launched as a
     * coroutine on the IO dispatcher; delegating the block's continuation to the suspend
     * function is the standard Java-side bridge, so suspension inside Foxlet is handled
     * by the coroutine machinery rather than by this thread.
     */
    private static <T> T await(Function1<Continuation<? super T>, Object> call) throws Exception {
        CoroutineScope scope = CoroutineScopeKt.CoroutineScope(
                Dispatchers.getIO().plus(JobKt.Job(null)));
        Deferred<T> deferred = BuildersKt.async(scope, EmptyCoroutineContext.INSTANCE,
                CoroutineStart.DEFAULT, (coroutineScope, continuation) -> call.invoke(continuation));
        CountDownLatch done = new CountDownLatch(1);
        deferred.invokeOnCompletion(throwable -> {
            done.countDown();
            return Unit.INSTANCE;
        });
        done.await();
        Throwable failure = deferred.getCompletionExceptionOrNull();
        if (failure != null) {
            if (failure instanceof Exception) {
                throw (Exception) failure;
            }
            throw new IllegalStateException(failure);
        }
        return deferred.getCompleted();
    }

    @SuppressLint("UnsafeDynamicallyLoadedCode")
    private static void ensureLibraries(Context context) throws Exception {
        if (librariesLoaded) {
            return;
        }
        File directory = new File(context.getNoBackupFilesDir(), DIRECTORY);
        File[] libraries = new File[LIBRARY_NAMES.length];
        boolean download = false;
        for (int i = 0; i < LIBRARY_NAMES.length; i++) {
            libraries[i] = new File(directory, LIBRARY_NAMES[i]);
            if (!libraries[i].isFile() || !LIBRARY_SHA256[i].equals(sha256(libraries[i]))) {
                download = true;
            }
        }
        if (download) {
            downloadLibraries(directory, libraries);
        }
        // Loaded by path first, in dependency order. Foxlet then finds libfoxlet.so
        // already loaded instead of looking in the app's native library directory,
        // where an extension cannot put it.
        for (File library : libraries) {
            System.load(library.getPath());
        }
        librariesLoaded = true;
    }

    private static void downloadLibraries(File directory, File[] libraries) throws Exception {
        if (!directory.isDirectory() && !directory.mkdirs()) {
            throw new IllegalStateException("Cannot create " + directory);
        }
        File[] temporary = new File[LIBRARY_NAMES.length];
        boolean[] found = new boolean[LIBRARY_NAMES.length];
        for (int i = 0; i < LIBRARY_NAMES.length; i++) {
            temporary[i] = new File(directory, LIBRARY_NAMES[i] + ".tmp");
        }
        HttpURLConnection connection = (HttpURLConnection) new URL(AAR_URL).openConnection();
        connection.setConnectTimeout(15_000);
        connection.setReadTimeout(60_000);
        try (InputStream input = connection.getInputStream();
             ZipInputStream zip = new ZipInputStream(input)) {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                for (int i = 0; i < LIBRARY_NAMES.length; i++) {
                    if (("jni/arm64-v8a/" + LIBRARY_NAMES[i]).equals(entry.getName())) {
                        try (FileOutputStream output = new FileOutputStream(temporary[i])) {
                            byte[] buffer = new byte[64 * 1024];
                            int read;
                            while ((read = zip.read(buffer)) >= 0) {
                                output.write(buffer, 0, read);
                            }
                        }
                        found[i] = true;
                    }
                }
            }
        } finally {
            connection.disconnect();
        }
        for (int i = 0; i < LIBRARY_NAMES.length; i++) {
            if (!found[i] || !LIBRARY_SHA256[i].equals(sha256(temporary[i]))) {
                for (File file : temporary) {
                    //noinspection ResultOfMethodCallIgnored
                    file.delete();
                }
                throw new IllegalStateException(
                        "Foxlet native library missing or checksum mismatch: " + LIBRARY_NAMES[i]);
            }
        }
        for (int i = 0; i < LIBRARY_NAMES.length; i++) {
            //noinspection ResultOfMethodCallIgnored
            libraries[i].delete();
            if (!temporary[i].renameTo(libraries[i])) {
                throw new IllegalStateException("Cannot install " + LIBRARY_NAMES[i]);
            }
            // Read-only, as Android requires for libraries loaded from app storage
            // on newer versions.
            //noinspection ResultOfMethodCallIgnored
            libraries[i].setReadOnly();
        }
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
