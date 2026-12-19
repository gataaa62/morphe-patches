package app.morphe.extension.assistant;

import android.annotation.SuppressLint;
import android.content.Context;
import android.os.Build;

import androidx.annotation.Nullable;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.ShortBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import app.morphe.extension.shared.Logger;

/**
 * On-device lyric translation with ONNX Runtime: OPUS-MT (Helsinki-NLP Marian models,
 * Xenova ONNX exports), M2M100-418M (Meta, MIT), NLLB-200 distilled 600M (Meta,
 * CC-BY-NC-4.0), HY-MT1.5-1.8B (Tencent, onnx-community q4f16 export) and
 * PLaMo 3 Translate 0.8B (Preferred Networks, TeamFlaxia q4f16 export; Built with
 * PLaMo). Free, no API key; each model downloads on first use into app-private storage
 * and then works offline. Downloads are large: OPUS-MT about 140 MB per language pair,
 * M2M100 about 640 MB, NLLB about 900 MB, HY-MT1.5 about 1.2 GB, PLaMo about 710 MB.
 *
 * <p>Like {@link LyricsTranslateBridge}, the ONNX Runtime classes are bundled with the
 * extension but its native libraries cannot be: they are downloaded from the same AAR
 * version the classes were built with, verified by SHA-256 (arm64), extracted into
 * app-private storage and loaded before ONNX Runtime looks for them in the app.
 *
 * <p>Tokenizers are pure Java: SentencePiece unigram (OPUS-MT) and BPE (NLLB) models are
 * parsed from their protobuf files, the M2M100 metaspace BPE, the HY-MT byte-level
 * BPE and the PLaMo unigram (byte fallback, raw text) tokenizers from their
 * tokenizer.json. Decoding is greedy, one line at a time.
 *
 * <p>All methods block and must be called off the main thread.
 */
public final class LyricsOnnxTranslateBridge {

    public static final String PROVIDER_OPUS_MT = "opus_mt";
    public static final String PROVIDER_M2M100 = "m2m100";
    public static final String PROVIDER_NLLB = "nllb";
    public static final String PROVIDER_HY_MT = "hy_mt";
    public static final String PROVIDER_PLAMO = "plamo";

    private static final String DIRECTORY = "onnx_translate";

    // ONNX Runtime Android. Keep in step with the onnxruntime version in
    // gradle/libs.versions.toml; the native libraries below come from this exact AAR.
    private static final String ORT_VERSION = "1.32.0";
    private static final String ORT_AAR_URL = "https://repo1.maven.org/maven2/"
            + "com/microsoft/onnxruntime/onnxruntime-android/" + ORT_VERSION
            + "/onnxruntime-android-" + ORT_VERSION + ".aar";
    /** SHA-256 of jni/arm64-v8a/libonnxruntime.so inside the AAR above. */
    private static final String ORT_ARM64_SO_SHA256 =
            "cdb41e8b7d0e3cb5e000c705e9904979c3b11de6e4614d2e4398e04ae8dcb1bb";
    /** SHA-256 of jni/arm64-v8a/libonnxruntime4j_jni.so inside the AAR above. */
    private static final String ORT_ARM64_JNI_SHA256 =
            "9fcb6da1a9f6e76949a3a4e5902010d67c3db359b6b3e319b7c3b92c5db2e86e";

    private static final int MAX_SEQ2SEQ_TOKENS = 128;
    private static final int MAX_HY_MT_TOKENS = 96;
    private static final int MAX_PLAMO_TOKENS = 96;

    private static volatile boolean ortLoaded;
    private static OrtEnvironment environment;

    /**
     * What the current call is doing ("download", "session-encoder", "run-step",
     * ...), for the failure toast: the toast only shows about two lines, so the
     * stage and the start of the exception message have to fit in it.
     * translateLines is synchronized, so a plain static is enough.
     */
    private static String stage = "init";

    // Loaded models are kept for the next call; translation is synchronized, so no
    // locking beyond that is needed. Only the most recent model of each kind is kept.
    private static String cachedOpusRepo;
    private static OpusModel cachedOpus;
    private static Seq2SeqModel cachedM2m100;
    private static MetaspaceBpeTokenizer cachedM2m100Tokenizer;
    private static Seq2SeqModel cachedNllb;
    private static SpmModel cachedNllbTokenizer;
    private static HyMtModel cachedHyMt;
    private static PlamoModel cachedPlamo;

    private LyricsOnnxTranslateBridge() {
    }

    public static String modelName(String providerId) {
        if (PROVIDER_OPUS_MT.equals(providerId)) {
            return "OPUS-MT (ONNX)";
        }
        if (PROVIDER_M2M100.equals(providerId)) {
            return "M2M100-418M (ONNX)";
        }
        if (PROVIDER_NLLB.equals(providerId)) {
            return "NLLB-200 600M (ONNX)";
        }
        if (PROVIDER_HY_MT.equals(providerId)) {
            return "HY-MT1.5-1.8B (ONNX)";
        }
        if (PROVIDER_PLAMO.equals(providerId)) {
            return "PLaMo 3 Translate 0.8B (ONNX)";
        }
        return "ONNX";
    }

    /**
     * Translates every line into {@code targetLanguage} (a language tag such as "ja").
     * The source language is guessed from the script of the lyrics; Latin script is taken
     * as English. Downloads the ONNX Runtime native libraries and the model on first use.
     *
     * @return Translated lines, same size and order as {@code lines}, or null on failure
     *         (including an unsupported language pair or source == target).
     */
    @Nullable
    public static synchronized List<String> translateLines(Context context,
                                                           String providerId,
                                                           List<String> lines,
                                                           String targetLanguage) {
        try {
            if (context == null || lines == null || targetLanguage == null) {
                return null;
            }
            String target = normalizeLanguage(targetLanguage);
            String source = detectSourceLanguage(lines);
            if (target == null || source == null || source.equals(target)) {
                return null;
            }
            Context appContext = context.getApplicationContext();
            stage = "init";
            ensureOrtRuntime(appContext);
            if (PROVIDER_OPUS_MT.equals(providerId)) {
                return translateOpus(appContext, lines, source, target);
            }
            if (PROVIDER_M2M100.equals(providerId)) {
                return translateM2m100(appContext, lines, source, target);
            }
            if (PROVIDER_NLLB.equals(providerId)) {
                return translateNllb(appContext, lines, source, target);
            }
            if (PROVIDER_HY_MT.equals(providerId)) {
                return translateHyMt(appContext, lines, source, target);
            }
            if (PROVIDER_PLAMO.equals(providerId)) {
                return translatePlamo(appContext, lines, source, target);
            }
            return null;
        } catch (Throwable ex) {
            // Include the exception in the message itself: printException also
            // surfaces it as a toast, and without the cause the toast only says
            // the translation failed, which is not enough to diagnose on device.
            String detail = ex.getMessage() != null
                    ? ex.getMessage() : ex.getClass().getSimpleName();
            // OrtException messages start with this boilerplate; the useful part
            // (missing input, node name, ...) follows it.
            detail = detail.replaceFirst("^Error code - [A-Z_]+ - ", "");
            String fullMessage = providerId + " " + stage + ": " + detail;
            final String message = fullMessage.length() > 90
                    ? fullMessage.substring(0, 90) : fullMessage;
            Logger.printException(() -> message, ex);
            return null;
        }
    }

    @Nullable
    private static String normalizeLanguage(String language) {
        String tag = language.toLowerCase(Locale.ROOT).replace('_', '-');
        int dash = tag.indexOf('-');
        if (dash > 0) {
            tag = tag.substring(0, dash);
        }
        switch (tag) {
            case "ja": case "en": case "ko": case "zh": case "ru":
            case "ar": case "hi": case "th": case "el": case "he":
                return tag;
            case "jp":
                return "ja";
            case "iw":
                return "he";
            default:
                return null;
        }
    }

    /**
     * Script-based source guess, mirroring {@link LyricsTranslateBridge}: kana is
     * Japanese, hangul Korean, han Chinese, Cyrillic Russian, Arabic Arabic, Devanagari
     * Hindi, Thai Thai, Greek Greek, Hebrew Hebrew, and anything else Latin is English.
     */
    @Nullable
    private static String detectSourceLanguage(List<String> lines) {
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
        if (kana >= 2) return "ja";
        if (hangul > 0) return "ko";
        if (han > 0) return "zh";
        if (cyrillic > 0) return "ru";
        if (arabic > 0) return "ar";
        if (devanagari > 0) return "hi";
        if (thai > 0) return "th";
        if (greek > 0) return "el";
        if (hebrew > 0) return "he";
        if (latin > 0) return "en";
        return null;
    }

    // ------------------------------------------------------------------
    // ONNX Runtime native libraries
    // ------------------------------------------------------------------

    @SuppressLint("UnsafeDynamicallyLoadedCode")
    private static void ensureOrtRuntime(Context context) throws Exception {
        if (ortLoaded) {
            return;
        }
        File directory = new File(new File(context.getNoBackupFilesDir(), DIRECTORY), "runtime");
        File library = new File(directory, "libonnxruntime.so");
        File jni = new File(directory, "libonnxruntime4j_jni.so");
        String abi = Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "arm64-v8a";
        boolean arm64 = "arm64-v8a".equals(abi);
        if (!library.isFile() || !jni.isFile()
                || (arm64 && !ORT_ARM64_SO_SHA256.equals(sha256(library)))
                || (arm64 && !ORT_ARM64_JNI_SHA256.equals(sha256(jni)))) {
            downloadOrtLibraries(directory, abi, library, jni);
        }
        // Loaded by path, as an extension cannot put libraries in the app's native
        // library directory.
        System.load(library.getPath());
        System.load(jni.getPath());
        // On Android, ONNX Runtime's init() calls
        // System.loadLibrary("onnxruntime4j_jni"), which only searches the app's
        // native library directory and fails even though the library is already
        // loaded by path above (the onnxruntime.native.path property and the
        // .skip properties are only honoured off Android). Run the rest of init()
        // by hand instead; the native methods are already registered by
        // JNI_OnLoad. This must happen before touching OrtEnvironment (or any
        // other ONNX Runtime class): their static initializers call init(), and
        // if that throws, the class is marked erroneous for the rest of the
        // process and every later use fails with NoClassDefFoundError, even
        // after a successful manual initialization. init() itself is guarded
        // by the loaded flag initializeOrtManually() sets, so the static
        // initializers become no-ops afterwards.
        try {
            initializeOrtManually();
        } catch (Throwable ex) {
            // Fall back to putting the download directory on the class loader's
            // native library search path, so init()'s loadLibrary() finds the
            // library when OrtEnvironment is first touched below.
            Logger.printInfo(() -> "ONNX Runtime manual initialization failed, "
                    + "trying class loader search path: " + ex);
            injectNativeLibraryDirectory(directory);
        }
        environment = OrtEnvironment.getEnvironment();
        ortLoaded = true;
    }

    /**
     * The part of {@code ai.onnxruntime.OnnxRuntime.init()} after the native libraries
     * are loaded, for the pinned ONNX Runtime version above. The class and its members
     * are kept unobfuscated by the assistant extension's ProGuard rules.
     */
    private static void initializeOrtManually() throws Exception {
        Class<?> runtime = Class.forName("ai.onnxruntime.OnnxRuntime");
        java.lang.reflect.Field loaded = runtime.getDeclaredField("loaded");
        loaded.setAccessible(true);
        if (loaded.getBoolean(null)) {
            return;
        }
        long apiHandle = (Long) invokeOrt(runtime, "initialiseAPIBase",
                new Class<?>[]{int.class}, 31);
        if (apiHandle == 0) {
            throw new IllegalStateException(
                    "ONNX Runtime native library does not match the bundled classes");
        }
        setOrtField(runtime, "ortApiHandle", apiHandle);
        long trainingHandle = (Long) invokeOrt(runtime, "initialiseTrainingAPIBase",
                new Class<?>[]{long.class, int.class}, apiHandle, 23);
        setOrtField(runtime, "ortTrainingApiHandle", trainingHandle);
        setOrtField(runtime, "ortCompileApiHandle",
                invokeOrt(runtime, "initialiseCompileAPIBase",
                        new Class<?>[]{long.class}, apiHandle));
        setOrtField(runtime, "trainingEnabled", trainingHandle != 0);
        setOrtField(runtime, "providers",
                invokeOrt(runtime, "initialiseProviders",
                        new Class<?>[]{long.class}, apiHandle));
        setOrtField(runtime, "version",
                invokeOrt(runtime, "initialiseVersion", new Class<?>[0]));
        loaded.setBoolean(null, true);
    }

    private static Object invokeOrt(Class<?> runtime, String name, Class<?>[] types,
                                    Object... arguments) throws Exception {
        java.lang.reflect.Method method = runtime.getDeclaredMethod(name, types);
        method.setAccessible(true);
        return method.invoke(null, arguments);
    }

    private static void setOrtField(Class<?> runtime, String name, Object value)
            throws Exception {
        java.lang.reflect.Field field = runtime.getDeclaredField(name);
        field.setAccessible(true);
        field.set(null, value);
    }

    /**
     * Best-effort fallback: adds {@code directory} to the class loader's native
     * library search path so {@code System.loadLibrary} finds the downloaded
     * libraries. This reaches into {@code BaseDexClassLoader}/{@code DexPathList}
     * internals, whose shape varies by Android version and which hidden-API
     * restrictions may block, so failure here is only logged; the manual
     * initialization above is the primary route.
     */
    private static void injectNativeLibraryDirectory(File directory) {
        try {
            ClassLoader loader = LyricsOnnxTranslateBridge.class.getClassLoader();
            // BaseDexClassLoader declares pathList; walk up to find it.
            java.lang.reflect.Field pathListField = null;
            Class<?> loaderClass = loader.getClass();
            while (pathListField == null && loaderClass != null) {
                try {
                    pathListField = loaderClass.getDeclaredField("pathList");
                } catch (NoSuchFieldException ignored) {
                    loaderClass = loaderClass.getSuperclass();
                }
            }
            if (pathListField == null) {
                throw new NoSuchFieldException("pathList");
            }
            pathListField.setAccessible(true);
            Object pathList = pathListField.get(loader);

            // nativeLibraryDirectories is a List<File> on newer Android and a
            // File[] on older versions.
            java.lang.reflect.Field directoriesField =
                    pathList.getClass().getDeclaredField("nativeLibraryDirectories");
            directoriesField.setAccessible(true);
            Object directories = directoriesField.get(pathList);
            if (directories instanceof List) {
                @SuppressWarnings("unchecked")
                List<File> list = (List<File>) directories;
                if (!list.contains(directory)) {
                    list.add(0, directory);
                }
            } else if (directories instanceof File[]) {
                File[] old = (File[]) directories;
                File[] updated = new File[old.length + 1];
                updated[0] = directory;
                System.arraycopy(old, 0, updated, 1, old.length);
                directoriesField.set(pathList, updated);
            }

            // Newer Android resolves libraries through nativeLibraryPathElements
            // instead of the directory list, so prepend an element as well when
            // that field exists.
            try {
                java.lang.reflect.Field elementsField =
                        pathList.getClass().getDeclaredField("nativeLibraryPathElements");
                elementsField.setAccessible(true);
                Object elements = elementsField.get(pathList);
                if (elements != null && elements.getClass().isArray()) {
                    Class<?> elementClass = elements.getClass().getComponentType();
                    java.lang.reflect.Constructor<?> constructor =
                            elementClass.getDeclaredConstructor(File.class);
                    constructor.setAccessible(true);
                    int length = java.lang.reflect.Array.getLength(elements);
                    Object updated = java.lang.reflect.Array.newInstance(
                            elementClass, length + 1);
                    java.lang.reflect.Array.set(updated, 0,
                            constructor.newInstance(directory));
                    System.arraycopy(elements, 0, updated, 1, length);
                    elementsField.set(pathList, updated);
                }
            } catch (Throwable ignored) {
                // Older Android has no such field; the directory list is enough.
            }
        } catch (Throwable ex) {
            Logger.printInfo(() -> "Could not add ONNX Runtime directory to the "
                    + "class loader search path: " + ex);
        }
    }

    private static void downloadOrtLibraries(File directory, String abi,
                                             File library, File jni) throws Exception {
        if (!directory.isDirectory() && !directory.mkdirs()) {
            throw new IllegalStateException("Cannot create " + directory);
        }
        Map<String, File> wanted = new LinkedHashMap<>();
        wanted.put("jni/" + abi + "/libonnxruntime.so", library);
        wanted.put("jni/" + abi + "/libonnxruntime4j_jni.so", jni);
        HttpURLConnection connection = (HttpURLConnection) new URL(ORT_AAR_URL).openConnection();
        connection.setConnectTimeout(15_000);
        connection.setReadTimeout(120_000);
        try (InputStream input = connection.getInputStream();
             ZipInputStream zip = new ZipInputStream(input)) {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                File target = wanted.remove(entry.getName());
                if (target == null) {
                    continue;
                }
                File temporary = new File(directory, target.getName() + ".tmp");
                try (FileOutputStream output = new FileOutputStream(temporary)) {
                    copy(zip, output);
                }
                install(temporary, target);
                if (wanted.isEmpty()) {
                    break;
                }
            }
        } finally {
            connection.disconnect();
        }
        if (!wanted.isEmpty()) {
            throw new IllegalStateException("No " + wanted.keySet() + " in ONNX Runtime AAR");
        }
        if ("arm64-v8a".equals(abi)
                && (!ORT_ARM64_SO_SHA256.equals(sha256(library))
                || !ORT_ARM64_JNI_SHA256.equals(sha256(jni)))) {
            throw new IllegalStateException("ONNX Runtime native library checksum mismatch");
        }
        // Read-only, as Android requires for libraries loaded from app storage on newer versions.
        //noinspection ResultOfMethodCallIgnored
        library.setReadOnly();
        //noinspection ResultOfMethodCallIgnored
        jni.setReadOnly();
    }

    // ------------------------------------------------------------------
    // Model file downloads (Hugging Face)
    // ------------------------------------------------------------------

    /** One file of a model: path in the repo, local name, expected size and SHA-256. */
    private static final class ModelFile {
        final String repoPath;
        final String localName;
        final long size; // -1 when not known ahead of time
        @Nullable final String sha256;

        ModelFile(String repoPath, String localName, long size, @Nullable String sha256) {
            this.repoPath = repoPath;
            this.localName = localName;
            this.size = size;
            this.sha256 = sha256;
        }
    }

    /** The repo (or file in it) does not exist; used to probe OPUS-MT language pairs. */
    private static final class MissingModelException extends Exception {
        MissingModelException(String message) {
            super(message);
        }
    }

    private static File modelDirectory(Context context, String name) throws Exception {
        File directory = new File(new File(context.getNoBackupFilesDir(), DIRECTORY), name);
        if (!directory.isDirectory() && !directory.mkdirs()) {
            throw new IllegalStateException("Cannot create " + directory);
        }
        return directory;
    }

    private static void ensureModelFiles(File directory, String repo,
                                         List<ModelFile> files) throws Exception {
        stage = "download";
        for (ModelFile file : files) {
            File local = new File(directory, file.localName);
            if (local.isFile()
                    && (file.size < 0 || local.length() == file.size)
                    && (file.sha256 == null || file.sha256.equals(sha256(local)))) {
                continue;
            }
            downloadModelFile(directory, repo, file, local);
        }
    }

    private static void downloadModelFile(File directory, String repo,
                                          ModelFile file, File local) throws Exception {
        String url = "https://huggingface.co/" + repo + "/resolve/main/" + file.repoPath;
        Logger.printInfo(() -> "Downloading ONNX translation model file " + url);
        File temporary = new File(directory, file.localName + ".tmp");
        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        connection.setConnectTimeout(15_000);
        connection.setReadTimeout(120_000);
        try {
            int status = connection.getResponseCode();
            if (status == HttpURLConnection.HTTP_NOT_FOUND || status == 401) {
                throw new MissingModelException("No " + url + " (HTTP " + status + ")");
            }
            if (status != HttpURLConnection.HTTP_OK) {
                throw new IllegalStateException("HTTP " + status + " for " + url);
            }
            try (InputStream input = connection.getInputStream();
                 FileOutputStream output = new FileOutputStream(temporary)) {
                copy(input, output);
            }
            // For files without a pinned size, a cleanly closed but truncated
            // body would otherwise be installed and reused forever.
            long contentLength = connection.getContentLengthLong();
            if (file.size < 0 && contentLength > 0
                    && temporary.length() != contentLength) {
                long downloaded = temporary.length();
                //noinspection ResultOfMethodCallIgnored
                temporary.delete();
                throw new IllegalStateException("Truncated download for "
                        + file.repoPath + ": " + downloaded
                        + " != " + contentLength);
            }
        } finally {
            connection.disconnect();
        }
        if (file.size >= 0 && temporary.length() != file.size) {
            long downloaded = temporary.length();
            //noinspection ResultOfMethodCallIgnored
            temporary.delete();
            throw new IllegalStateException("Size mismatch for " + file.repoPath
                    + ": " + downloaded + " != " + file.size);
        }
        if (file.sha256 != null && !file.sha256.equals(sha256(temporary))) {
            //noinspection ResultOfMethodCallIgnored
            temporary.delete();
            throw new IllegalStateException("Checksum mismatch for " + file.repoPath);
        }
        install(temporary, local);
    }

    private static void install(File temporary, File target) throws Exception {
        if (target.exists() && !target.delete()) {
            throw new IllegalStateException("Cannot replace " + target);
        }
        if (!temporary.renameTo(target)) {
            throw new IllegalStateException("Cannot install " + target);
        }
    }

    private static void copy(InputStream input, FileOutputStream output) throws Exception {
        byte[] buffer = new byte[64 * 1024];
        int read;
        while ((read = input.read(buffer)) >= 0) {
            output.write(buffer, 0, read);
        }
    }

    private static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream input = new FileInputStream(file)) {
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

    private static String readText(File file) throws Exception {
        try (InputStream input = new FileInputStream(file);
             ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[64 * 1024];
            int read;
            while ((read = input.read(buffer)) >= 0) {
                output.write(buffer, 0, read);
            }
            return output.toString(StandardCharsets.UTF_8.name());
        }
    }

    private static OrtSession createSession(File model) throws Exception {
        return createSession(model, OrtSession.SessionOptions.OptLevel.ALL_OPT);
    }

    private static OrtSession createSession(File model,
                                            OrtSession.SessionOptions.OptLevel optLevel)
            throws Exception {
        String name = model.getName();
        stage = name.startsWith("encoder") ? "session-encoder"
                : name.startsWith("decoder_with_past") ? "session-decoder-past"
                : name.startsWith("decoder") ? "session-decoder" : "session";
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            int threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
            options.setIntraOpNumThreads(threads);
            options.setOptimizationLevel(optLevel);
            return environment.createSession(model.getPath(), options);
        } finally {
            options.close();
        }
    }

    private static OnnxTensor longTensor(long[] values, long[] shape) throws Exception {
        ByteBuffer buffer = ByteBuffer.allocateDirect(values.length * Long.BYTES)
                .order(ByteOrder.nativeOrder());
        LongBuffer longs = buffer.asLongBuffer();
        longs.put(values);
        longs.rewind();
        return OnnxTensor.createTensor(environment, longs, shape);
    }

    private static OnnxTensor boolTensor(boolean value) throws Exception {
        return OnnxTensor.createTensor(environment, new boolean[]{value});
    }

    private static int argmax(FloatBuffer logits, int offset, int size,
                              boolean[] suppressed) {
        int best = -1;
        float bestValue = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < size; i++) {
            if (i < suppressed.length && suppressed[i]) {
                continue;
            }
            float value = logits.get(offset + i);
            if (value > bestValue) {
                bestValue = value;
                best = i;
            }
        }
        return best;
    }

    // ------------------------------------------------------------------
    // Encoder-decoder models (OPUS-MT, M2M100, NLLB)
    // ------------------------------------------------------------------

    /**
     * Greedy decoding over the Xenova/optimum export layout: an encoder plus either
     * two decoder sessions (without past for the first step, which computes the
     * encoder key/values, and with past for later steps; OPUS-MT) or one merged
     * decoder session switched by its {@code use_cache_branch} input (M2M100, NLLB).
     * The merged layout keeps only two sessions resident, which matters for the
     * larger models: NLLB drops from about 1.34 GB of weights to about 900 MB.
     */
    private static final class Seq2SeqModel implements AutoCloseable {
        private final OrtSession encoder;
        private final OrtSession decoder;
        @Nullable
        private final OrtSession decoderWithPast;
        private final boolean merged;

        Seq2SeqModel(File directory) throws Exception {
            this(directory, false);
        }

        Seq2SeqModel(File directory, boolean merged) throws Exception {
            this.merged = merged;
            encoder = createSession(new File(directory, "encoder_model_quantized.onnx"));
            try {
                if (merged) {
                    decoder = createSession(new File(directory,
                            "decoder_model_merged_quantized.onnx"));
                    decoderWithPast = null;
                } else {
                    decoder = createSession(
                            new File(directory, "decoder_model_quantized.onnx"));
                    decoderWithPast = createSession(new File(directory,
                            "decoder_with_past_model_quantized.onnx"));
                }
            } catch (Throwable ex) {
                encoder.close();
                throw ex;
            }
        }

        /**
         * Dummy past for the merged decoder's first step ({@code use_cache_branch}
         * false): decoder past with sequence length 0, encoder past with length 1
         * (a zero-length encoder past makes the merged graph's reshape fail). The
         * caller owns the tensors and must close them after the run.
         */
        private Map<String, OnnxTensor> dummyPast() throws Exception {
            Map<String, OnnxTensor> past = new LinkedHashMap<>();
            try {
                for (Map.Entry<String, ai.onnxruntime.NodeInfo> entry
                        : decoder.getInputInfo().entrySet()) {
                    String name = entry.getKey();
                    if (!name.startsWith("past_key_values.")) {
                        continue;
                    }
                    long[] shape = ((ai.onnxruntime.TensorInfo) entry.getValue().getInfo())
                            .getShape();
                    long heads = shape.length > 1 && shape[1] > 0 ? shape[1] : 16;
                    long headDim = shape.length > 3 && shape[3] > 0 ? shape[3] : 64;
                    long sequence = name.contains(".encoder.") ? 1 : 0;
                    FloatBuffer zeros = ByteBuffer
                            .allocateDirect((int) (heads * sequence * headDim)
                                    * Float.BYTES)
                            .order(ByteOrder.nativeOrder()).asFloatBuffer();
                    past.put(name, OnnxTensor.createTensor(environment, zeros,
                            new long[]{1, heads, sequence, headDim}));
                }
            } catch (Throwable ex) {
                closeTensors(past);
                throw ex;
            }
            return past;
        }

        /**
         * @param sourceIds     encoder input ids
         * @param decoderPrefix first decoder input, e.g. [pad] for OPUS-MT or
         *                      [eos, targetLanguage] for NLLB
         * @param suppressed    token ids that must never be generated (pad, ...)
         * @return generated token ids, without the final eos
         */
        List<Integer> generate(int[] sourceIds, int[] decoderPrefix, int eosId,
                               boolean[] suppressed, int maxTokens) throws Exception {
            long[] source = new long[sourceIds.length];
            long[] mask = new long[sourceIds.length];
            for (int i = 0; i < sourceIds.length; i++) {
                source[i] = sourceIds[i];
                mask[i] = 1;
            }
            List<Integer> generated = new ArrayList<>();
            OrtSession.Result encoderResult = null;
            OrtSession.Result firstResult = null;
            OrtSession.Result pastResult = null;
            try {
                stage = "run-encoder";
                Map<String, OnnxTensor> encoderInputs = new LinkedHashMap<>();
                encoderInputs.put("input_ids", longTensor(source, new long[]{1, source.length}));
                encoderInputs.put("attention_mask", longTensor(mask, new long[]{1, mask.length}));
                try {
                    encoderResult = encoder.run(encoderInputs);
                } finally {
                    closeTensors(encoderInputs);
                }
                OnnxValue hiddenStates = encoderResult.get("last_hidden_state")
                        .orElseThrow(() -> new IllegalStateException("No last_hidden_state"));

                long[] prefix = new long[decoderPrefix.length];
                for (int i = 0; i < decoderPrefix.length; i++) {
                    prefix[i] = decoderPrefix[i];
                }
                Map<String, OnnxTensor> decoderInputs = new LinkedHashMap<>();
                decoderInputs.put("input_ids", longTensor(prefix, new long[]{1, prefix.length}));
                decoderInputs.put("encoder_attention_mask",
                        longTensor(mask, new long[]{1, mask.length}));
                decoderInputs.put("encoder_hidden_states", (OnnxTensor) hiddenStates);
                if (merged) {
                    decoderInputs.put("use_cache_branch", boolTensor(false));
                    decoderInputs.putAll(dummyPast());
                }
                stage = "run-decoder";
                OrtSession.Result result;
                try {
                    result = decoder.run(decoderInputs);
                } finally {
                    decoderInputs.remove("encoder_hidden_states");
                    closeTensors(decoderInputs);
                }
                firstResult = result;
                pastResult = result;
                // Later steps take the encoder key/values as inputs on every
                // step, but only output the decoder ones (the merged decoder's
                // cache branch returns dummy encoder tensors), so the encoder
                // past from this first result must be kept and re-fed each step.
                // Feeding only the previous step's outputs fails from the second
                // step on (verified against opus-mt-en-jap and m2m100_418M).
                Map<String, OnnxTensor> encoderPast = new LinkedHashMap<>();
                for (Map.Entry<String, OnnxValue> entry : result) {
                    if (entry.getKey().startsWith("present.")
                            && entry.getKey().contains(".encoder.")) {
                        encoderPast.put("past_key_values."
                                        + entry.getKey().substring("present.".length()),
                                (OnnxTensor) entry.getValue());
                    }
                }
                int next = pickNext(result, suppressed);
                while (next != eosId && next >= 0 && generated.size() < maxTokens) {
                    generated.add(next);
                    stage = "run-step";
                    Map<String, OnnxTensor> stepInputs = new LinkedHashMap<>();
                    stepInputs.put("input_ids", longTensor(new long[]{next}, new long[]{1, 1}));
                    stepInputs.put("encoder_attention_mask",
                            longTensor(mask, new long[]{1, mask.length}));
                    if (merged) {
                        stepInputs.put("encoder_hidden_states", (OnnxTensor) hiddenStates);
                        stepInputs.put("use_cache_branch", boolTensor(true));
                    }
                    stepInputs.putAll(encoderPast);
                    for (Map.Entry<String, OnnxValue> entry : pastResult) {
                        if (entry.getKey().startsWith("present.")
                                && entry.getKey().contains(".decoder.")) {
                            stepInputs.put("past_key_values."
                                            + entry.getKey().substring("present.".length()),
                                    (OnnxTensor) entry.getValue());
                        }
                    }
                    OrtSession.Result stepResult;
                    try {
                        stepResult = (merged ? decoder : decoderWithPast).run(stepInputs);
                    } finally {
                        stepInputs.remove("encoder_hidden_states");
                        stepInputs.keySet().removeIf(name -> name.startsWith("past_key_values."));
                        closeTensors(stepInputs);
                    }
                    if (pastResult != firstResult) {
                        pastResult.close();
                    }
                    pastResult = stepResult;
                    next = pickNext(stepResult, suppressed);
                }
                return generated;
            } finally {
                if (pastResult != null && pastResult != firstResult) {
                    pastResult.close();
                }
                if (firstResult != null) {
                    firstResult.close();
                }
                if (encoderResult != null) {
                    encoderResult.close();
                }
            }
        }

        private static int pickNext(OrtSession.Result result, boolean[] suppressed)
                throws Exception {
            OnnxTensor logits = (OnnxTensor) result.get("logits")
                    .orElseThrow(() -> new IllegalStateException("No logits"));
            long[] shape = logits.getInfo().getShape();
            int sequence = (int) shape[1];
            int vocab = (int) shape[2];
            return argmax(logits.getFloatBuffer(), (sequence - 1) * vocab, vocab, suppressed);
        }

        @Override
        public void close() {
            closeQuietly(encoder);
            closeQuietly(decoder);
            if (decoderWithPast != null) {
                closeQuietly(decoderWithPast);
            }
        }
    }

    private static void closeTensors(Map<String, OnnxTensor> tensors) {
        for (OnnxTensor tensor : tensors.values()) {
            tensor.close();
        }
    }

    private static void closeQuietly(AutoCloseable closeable) {
        try {
            closeable.close();
        } catch (Throwable ignored) {
            // Nothing useful to do while releasing a model.
        }
    }

    /** Joins SentencePiece pieces back into text. */
    private static String detokenizePieces(List<String> pieces, String targetLanguage) {
        StringBuilder joined = new StringBuilder();
        for (String piece : pieces) {
            joined.append(piece);
        }
        String text = joined.toString().replace('▁', ' ').trim();
        if ("ja".equals(targetLanguage) || "zh".equals(targetLanguage)
                || "th".equals(targetLanguage)) {
            // These scripts are not written with spaces; SentencePiece still puts a
            // word marker in front of most pieces. Keep a space only between two
            // Latin/digit characters, where it separates real words.
            StringBuilder cleaned = new StringBuilder(text.length());
            for (int i = 0; i < text.length(); i++) {
                char c = text.charAt(i);
                if (c == ' ' && i > 0 && i + 1 < text.length()
                        && !(isLatinOrDigit(text.charAt(i - 1))
                        && isLatinOrDigit(text.charAt(i + 1)))) {
                    continue;
                }
                cleaned.append(c);
            }
            text = cleaned.toString();
        }
        return text;
    }

    private static boolean isLatinOrDigit(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    }

    // ------------------------------------------------------------------
    // OPUS-MT
    // ------------------------------------------------------------------

    /** Helsinki-NLP language codes as used in Xenova/opus-mt-&lt;src&gt;-&lt;tgt&gt; repos. */
    private static final Map<String, String[]> OPUS_CODES = new HashMap<>();
    static {
        OPUS_CODES.put("en", new String[]{"en"});
        OPUS_CODES.put("ja", new String[]{"jap", "ja"});
        OPUS_CODES.put("ko", new String[]{"ko", "kor"});
        OPUS_CODES.put("zh", new String[]{"zh", "zho"});
        OPUS_CODES.put("ru", new String[]{"ru", "rus"});
        OPUS_CODES.put("ar", new String[]{"ar", "ara"});
        OPUS_CODES.put("hi", new String[]{"hi", "hin"});
        OPUS_CODES.put("th", new String[]{"th", "tha"});
        OPUS_CODES.put("el", new String[]{"el", "ell"});
        OPUS_CODES.put("he", new String[]{"he", "heb"});
    }

    private static final class OpusModel implements AutoCloseable {
        final Seq2SeqModel model;
        final SpmModel sourceTokenizer;
        final Map<String, Integer> vocab;
        final List<String> idToPiece;
        final int eosId;
        final int padId;
        final int decoderStartId;
        final int unkId;

        OpusModel(File directory) throws Exception {
            JSONObject config = new JSONObject(readText(new File(directory, "config.json")));
            eosId = config.optInt("eos_token_id", 0);
            padId = config.optInt("pad_token_id", -1);
            decoderStartId = config.optInt("decoder_start_token_id", padId);
            JSONObject vocabJson = new JSONObject(readText(new File(directory, "vocab.json")));
            vocab = new HashMap<>();
            int maxId = -1;
            JSONArray names = vocabJson.names();
            for (int i = 0; names != null && i < names.length(); i++) {
                String piece = names.getString(i);
                int id = vocabJson.getInt(piece);
                vocab.put(piece, id);
                maxId = Math.max(maxId, id);
            }
            idToPiece = new ArrayList<>(Collections.nCopies(maxId + 1, (String) null));
            for (Map.Entry<String, Integer> entry : vocab.entrySet()) {
                idToPiece.set(entry.getValue(), entry.getKey());
            }
            unkId = vocab.getOrDefault("<unk>", 1);
            sourceTokenizer = SpmModel.load(new File(directory, "source.spm"));
            model = new Seq2SeqModel(directory);
        }

        String translateLine(String line, String targetLanguage) throws Exception {
            List<SpmModel.Piece> pieces = sourceTokenizer.encodeUnigram(line);
            int[] sourceIds = new int[pieces.size() + 1];
            for (int i = 0; i < pieces.size(); i++) {
                // Looked up by surface even for unknown pieces, like the Marian
                // tokenizer: a character missing from source.spm can still be in
                // the shared vocab (for example "!" in opus-mt-jap-en).
                Integer id = vocab.get(pieces.get(i).text);
                sourceIds[i] = id != null ? id : unkId;
            }
            sourceIds[pieces.size()] = eosId;
            boolean[] suppressed = new boolean[idToPiece.size()];
            if (padId >= 0 && padId < suppressed.length) {
                // Marian generation configs list the pad token as a bad word; without
                // this, greedy decoding emits pad forever.
                suppressed[padId] = true;
            }
            List<Integer> generated = model.generate(sourceIds,
                    new int[]{decoderStartId}, eosId, suppressed, MAX_SEQ2SEQ_TOKENS);
            List<String> targetPieces = new ArrayList<>(generated.size());
            for (int id : generated) {
                if (id >= 0 && id < idToPiece.size() && idToPiece.get(id) != null
                        && id != unkId) {
                    targetPieces.add(idToPiece.get(id));
                }
            }
            return detokenizePieces(targetPieces, targetLanguage);
        }

        @Override
        public void close() {
            model.close();
        }
    }

    /**
     * Known sizes and SHA-256 hashes for the en&lt;-&gt;ja pair (Hugging Face LFS oids and
     * locally computed hashes). Other pairs are downloaded without a pinned hash; their
     * config is still parsed and the sessions must load.
     */
    private static List<ModelFile> opusFiles(String repo) {
        boolean enJap = "Xenova/opus-mt-en-jap".equals(repo);
        boolean japEn = "Xenova/opus-mt-jap-en".equals(repo);
        List<ModelFile> files = new ArrayList<>();
        files.add(new ModelFile("config.json", "config.json",
                enJap || japEn ? 1377 : -1,
                enJap ? "4f2efbf2376779f8e2a4cbb55f9eed3a21779d0e5d4a29cba76b30ea302374a2"
                        : japEn ? "2ffd37346383283be98d4130708417e798f49d42c4172c2e678216d0d9f78188"
                        : null));
        files.add(new ModelFile("onnx/encoder_model_quantized.onnx",
                "encoder_model_quantized.onnx",
                enJap || japEn ? 43312542 : -1,
                enJap ? "4062a86cbec1d388e779294f07b784179d87a648c90771e94879b3a28cd96be7"
                        : japEn ? "cd2b38cf4665f1ebad54dc3628cf0e9186ee951171a988644fcc25ef2d74822c"
                        : null));
        files.add(new ModelFile("onnx/decoder_model_quantized.onnx",
                "decoder_model_quantized.onnx",
                enJap || japEn ? 50180002 : -1,
                enJap ? "2b0d117484d2bb22113428f0ab39b24ae3e753d1986ae399c22ff9f102e106b9"
                        : japEn ? "c3ad25f9cb754d86532b83f78dda0b387f240c2c54d6b3a3bd0b61455f4704fb"
                        : null));
        files.add(new ModelFile("onnx/decoder_with_past_model_quantized.onnx",
                "decoder_with_past_model_quantized.onnx",
                enJap || japEn ? 46908538 : -1,
                enJap ? "da221c434fca8a4a29b9b63f65696afd42df5f5a2042d866d61a2e163a42d659"
                        : japEn ? "94e8ca5eb02298e0153d83b90bd758057029db8078bd0bccfef222d5edc91479"
                        : null));
        files.add(new ModelFile("source.spm", "source.spm",
                enJap ? 508602 : japEn ? 1021944 : -1,
                enJap ? "375cbed8885a6d369e0493acfc69a066010a86f98f9bac02430cbeb1726934a6"
                        : japEn ? "7d5ec21daca7dccb7a9df371b699def40ddd9d0c24cef855e44e31a39b96af55"
                        : null));
        files.add(new ModelFile("target.spm", "target.spm",
                enJap ? 1021944 : japEn ? 508602 : -1,
                enJap ? "7d5ec21daca7dccb7a9df371b699def40ddd9d0c24cef855e44e31a39b96af55"
                        : japEn ? "375cbed8885a6d369e0493acfc69a066010a86f98f9bac02430cbeb1726934a6"
                        : null));
        files.add(new ModelFile("vocab.json", "vocab.json",
                enJap || japEn ? 1734978 : -1,
                enJap || japEn
                        ? "62f7857585e3cd6150bb420830076edede27caac6304778d8d81be41164e469d"
                        : null));
        return files;
    }

    @Nullable
    private static List<String> translateOpus(Context context, List<String> lines,
                                              String source, String target) throws Exception {
        OpusModel model = loadOpusModel(context, source, target);
        if (model != null) {
            List<String> out = new ArrayList<>(lines.size());
            for (String line : lines) {
                if (line == null || line.trim().isEmpty()) {
                    out.add(line == null ? "" : line);
                } else {
                    out.add(model.translateLine(line.trim(), target));
                }
            }
            return out;
        }
        // No direct pair (for example ko->ja): pivot through English when both legs
        // exist. Pairs with English on one side cannot pivot (en->ko, en->th, en->el
        // and en->he have no Xenova export) and return null.
        if (!"en".equals(source) && !"en".equals(target)) {
            List<String> english = translateOpus(context, lines, source, "en");
            if (english != null) {
                return translateOpus(context, english, "en", target);
            }
        }
        return null;
    }

    @Nullable
    private static OpusModel loadOpusModel(Context context, String source, String target)
            throws Exception {
        for (String sourceCode : OPUS_CODES.get(source)) {
            for (String targetCode : OPUS_CODES.get(target)) {
                String repo = "Xenova/opus-mt-" + sourceCode + "-" + targetCode;
                if (repo.equals(cachedOpusRepo) && cachedOpus != null) {
                    return cachedOpus;
                }
                File directory = modelDirectory(context,
                        "opus_mt_" + sourceCode + "_" + targetCode);
                try {
                    ensureModelFiles(directory, repo, opusFiles(repo));
                } catch (MissingModelException ex) {
                    continue;
                }
                OpusModel model = new OpusModel(directory);
                if (cachedOpus != null) {
                    cachedOpus.close();
                }
                cachedOpus = model;
                cachedOpusRepo = repo;
                return model;
            }
        }
        return null;
    }


    // ------------------------------------------------------------------
    // M2M100-418M
    // ------------------------------------------------------------------

    private static final String M2M100_REPO = "Xenova/m2m100_418M";
    /** M2M100 language token ids, from the added tokens of the Xenova tokenizer.json. */
    private static final Map<String, Integer> M2M100_LANGUAGES = new HashMap<>();
    static {
        M2M100_LANGUAGES.put("ja", 128046); // __ja__
        M2M100_LANGUAGES.put("en", 128022); // __en__
        M2M100_LANGUAGES.put("ko", 128052); // __ko__
        M2M100_LANGUAGES.put("zh", 128102); // __zh__
        M2M100_LANGUAGES.put("ru", 128077); // __ru__
        M2M100_LANGUAGES.put("ar", 128006); // __ar__
        M2M100_LANGUAGES.put("hi", 128036); // __hi__
        M2M100_LANGUAGES.put("th", 128090); // __th__
        M2M100_LANGUAGES.put("el", 128021); // __el__
        M2M100_LANGUAGES.put("he", 128035); // __he__
    }
    private static final int M2M100_EOS_ID = 2;
    private static final int M2M100_UNK_ID = 3;
    private static final int M2M100_VOCAB_SIZE = 128112;
    /** First language token; everything from here up is a language token. */
    private static final int M2M100_FIRST_LANGUAGE_ID = 128004;

    private static List<String> translateM2m100(Context context, List<String> lines,
                                                String source, String target) throws Exception {
        if (cachedM2m100 == null) {
            File directory = modelDirectory(context, "m2m100_418m");
            // About 640 MB in total (encoder + merged decoder, two sessions).
            // Sizes and SHA-256 hashes are the Hugging Face LFS oids of the
            // Xenova export (config/tokenizer hashes computed from the files).
            ensureModelFiles(directory, M2M100_REPO, Arrays.asList(
                    new ModelFile("config.json", "config.json", 908,
                            "1dbdf77ddc7809acd4c54ccf0eab46f840b40174afb1b6f6de8787244e832938"),
                    new ModelFile("onnx/encoder_model_quantized.onnx",
                            "encoder_model_quantized.onnx", 287856370,
                            "13a94e354a9140764eb81102d77d3ec6952d796e6f113c651eeb3c3443da0386"),
                    new ModelFile("onnx/decoder_model_merged_quantized.onnx",
                            "decoder_model_merged_quantized.onnx", 344128178,
                            "007654bcabb6cea6fd3bde34ce933137b431330b3755781145d7b6906270b45a"),
                    new ModelFile("tokenizer.json", "tokenizer.json", 7988527,
                            "03d9e111731c2d71f39a2c2a88499743e4c251385d07f0384b4349a23ba54363")));
            cachedM2m100Tokenizer = MetaspaceBpeTokenizer.load(
                    new File(directory, "tokenizer.json"));
            cachedM2m100 = new Seq2SeqModel(directory, true);
        }
        int sourceLanguage = M2M100_LANGUAGES.get(source);
        int targetLanguage = M2M100_LANGUAGES.get(target);
        boolean[] suppressed = new boolean[M2M100_VOCAB_SIZE];
        suppressed[0] = true; // <s>
        suppressed[1] = true; // <pad>
        for (int id = M2M100_FIRST_LANGUAGE_ID; id < M2M100_VOCAB_SIZE; id++) {
            suppressed[id] = true; // language tokens
        }
        List<String> out = new ArrayList<>(lines.size());
        for (String line : lines) {
            if (line == null || line.trim().isEmpty()) {
                out.add(line == null ? "" : line);
                continue;
            }
            List<Integer> pieceIds = cachedM2m100Tokenizer.encode(line.trim());
            int[] sourceIds = new int[pieceIds.size() + 2];
            sourceIds[0] = sourceLanguage;
            for (int i = 0; i < pieceIds.size(); i++) {
                sourceIds[i + 1] = pieceIds.get(i);
            }
            sourceIds[sourceIds.length - 1] = M2M100_EOS_ID;
            List<Integer> generated = cachedM2m100.generate(sourceIds,
                    new int[]{M2M100_EOS_ID, targetLanguage}, M2M100_EOS_ID, suppressed,
                    MAX_SEQ2SEQ_TOKENS);
            List<String> pieces = new ArrayList<>(generated.size());
            for (int id : generated) {
                if (id > M2M100_UNK_ID) {
                    String piece = cachedM2m100Tokenizer.piece(id);
                    if (piece != null) {
                        pieces.add(piece);
                    }
                }
            }
            out.add(detokenizePieces(pieces, target));
        }
        return out;
    }

    // ------------------------------------------------------------------
    // NLLB-200 distilled 600M
    // ------------------------------------------------------------------

    private static final String NLLB_REPO = "Xenova/nllb-200-distilled-600M";
    /** NLLB language token ids, from the added tokens of the Xenova tokenizer.json. */
    private static final Map<String, Integer> NLLB_LANGUAGES = new HashMap<>();
    static {
        NLLB_LANGUAGES.put("ja", 256079); // jpn_Jpan
        NLLB_LANGUAGES.put("en", 256047); // eng_Latn
        NLLB_LANGUAGES.put("ko", 256098); // kor_Hang
        NLLB_LANGUAGES.put("zh", 256200); // zho_Hans
        NLLB_LANGUAGES.put("ru", 256147); // rus_Cyrl
        NLLB_LANGUAGES.put("ar", 256011); // arb_Arab
        NLLB_LANGUAGES.put("hi", 256068); // hin_Deva
        NLLB_LANGUAGES.put("th", 256175); // tha_Thai
        NLLB_LANGUAGES.put("el", 256046); // ell_Grek
        NLLB_LANGUAGES.put("he", 256067); // heb_Hebr
    }
    private static final int NLLB_EOS_ID = 2;
    private static final int NLLB_UNK_ID = 3;
    private static final int NLLB_VOCAB_SIZE = 256206;

    private static List<String> translateNllb(Context context, List<String> lines,
                                              String source, String target) throws Exception {
        if (cachedNllb == null) {
            File directory = modelDirectory(context, "nllb_200_600m");
            // About 900 MB in total (encoder + merged decoder, two sessions; the
            // old decoder/decoder_with_past files may still sit in this directory
            // from earlier versions and are simply unused). Sizes and SHA-256
            // hashes are the Hugging Face LFS oids of the Xenova export.
            ensureModelFiles(directory, NLLB_REPO, Arrays.asList(
                    new ModelFile("config.json", "config.json", 873,
                            "52f035acb54ac80e5ef7fe78d6967f8ddf8e8799f078d1a92a2c8168d8ff4a20"),
                    new ModelFile("onnx/encoder_model_quantized.onnx",
                            "encoder_model_quantized.onnx", 419120483,
                            "5cde664eacba07a62f198857ec6c06e09572b1ebb77c8137f1fa99ac604a3a28"),
                    new ModelFile("onnx/decoder_model_merged_quantized.onnx",
                            "decoder_model_merged_quantized.onnx", 475505771,
                            "dd66608c2a4194e78f95548fa0e64f24302303698c5b09fa8e1f9e16ec00676b"),
                    new ModelFile("sentencepiece.bpe.model", "sentencepiece.bpe.model",
                            4852054,
                            "14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a")));
            cachedNllbTokenizer = SpmModel.load(
                    new File(directory, "sentencepiece.bpe.model"));
            cachedNllb = new Seq2SeqModel(directory, true);
        }
        int sourceLanguage = NLLB_LANGUAGES.get(source);
        int targetLanguage = NLLB_LANGUAGES.get(target);
        boolean[] suppressed = new boolean[NLLB_VOCAB_SIZE];
        suppressed[0] = true; // <s>
        suppressed[1] = true; // <pad>
        // Language tokens start at 256001; 256000 is the last normal piece.
        for (int id = 256001; id < NLLB_VOCAB_SIZE; id++) {
            suppressed[id] = true; // language and other added tokens
        }
        List<String> out = new ArrayList<>(lines.size());
        for (String line : lines) {
            if (line == null || line.trim().isEmpty()) {
                out.add(line == null ? "" : line);
                continue;
            }
            // -1 marks unknown pieces: a real piece can also have spm id 3
            // ('an'), which must not be confused with the model unk id.
            List<Integer> pieceIds = cachedNllbTokenizer.encodeBpe(line.trim(), -1);
            int[] sourceIds = new int[pieceIds.size() + 2];
            sourceIds[0] = sourceLanguage;
            for (int i = 0; i < pieceIds.size(); i++) {
                // SentencePiece ids sit one below the model ids: the model
                // inserts <pad> at 1 and moves <unk> to 3, shifting every
                // normal piece up by one (spm 'an' 3 is model 4, the last
                // spm piece 255999 is model 256000).
                int pieceId = pieceIds.get(i);
                sourceIds[i + 1] = pieceId < 0 ? NLLB_UNK_ID : pieceId + 1;
            }
            sourceIds[sourceIds.length - 1] = NLLB_EOS_ID;
            List<Integer> generated = cachedNllb.generate(sourceIds,
                    new int[]{NLLB_EOS_ID, targetLanguage}, NLLB_EOS_ID, suppressed,
                    MAX_SEQ2SEQ_TOKENS);
            List<String> pieces = new ArrayList<>(generated.size());
            for (int id : generated) {
                if (id > NLLB_UNK_ID && id - 1 < cachedNllbTokenizer.pieceCount()) {
                    pieces.add(cachedNllbTokenizer.piece(id - 1));
                }
            }
            out.add(detokenizePieces(pieces, target));
        }
        return out;
    }

    // ------------------------------------------------------------------
    // HY-MT1.5-1.8B (decoder-only, chat template)
    // ------------------------------------------------------------------

    private static final String HY_MT_REPO = "onnx-community/HY-MT1.5-1.8B-ONNX";
    private static final int HY_MT_BOS_ID = 120000;      // <｜hy_begin▁of▁sentence｜>
    private static final int HY_MT_USER_ID = 120006;     // <｜hy_User｜>
    private static final int HY_MT_ASSISTANT_ID = 120007; // <｜hy_Assistant｜>
    private static final int HY_MT_EOS_ID = 120020;      // <｜hy_place▁holder▁no▁2｜>
    private static final int HY_MT_END_ID = 120001;      // <｜hy_end▁of▁sentence｜>
    private static final int HY_MT_LAYERS = 32;
    private static final int HY_MT_KV_HEADS = 4;
    private static final int HY_MT_HEAD_DIM = 128;

    private static final Map<String, String> LANGUAGE_NAMES_EN = new HashMap<>();
    private static final Map<String, String> LANGUAGE_NAMES_ZH = new HashMap<>();
    static {
        LANGUAGE_NAMES_EN.put("ja", "Japanese");
        LANGUAGE_NAMES_EN.put("en", "English");
        LANGUAGE_NAMES_EN.put("ko", "Korean");
        LANGUAGE_NAMES_EN.put("zh", "Chinese");
        LANGUAGE_NAMES_EN.put("ru", "Russian");
        LANGUAGE_NAMES_EN.put("ar", "Arabic");
        LANGUAGE_NAMES_EN.put("hi", "Hindi");
        LANGUAGE_NAMES_EN.put("th", "Thai");
        LANGUAGE_NAMES_EN.put("el", "Greek");
        LANGUAGE_NAMES_EN.put("he", "Hebrew");
        LANGUAGE_NAMES_ZH.put("ja", "日语");
        LANGUAGE_NAMES_ZH.put("en", "英语");
        LANGUAGE_NAMES_ZH.put("ko", "韩语");
        LANGUAGE_NAMES_ZH.put("zh", "中文");
        LANGUAGE_NAMES_ZH.put("ru", "俄语");
        LANGUAGE_NAMES_ZH.put("ar", "阿拉伯语");
        LANGUAGE_NAMES_ZH.put("hi", "印地语");
        LANGUAGE_NAMES_ZH.put("th", "泰语");
        LANGUAGE_NAMES_ZH.put("el", "希腊语");
        LANGUAGE_NAMES_ZH.put("he", "希伯来语");
    }

    private static final class HyMtModel implements AutoCloseable {
        final OrtSession session;
        final ByteBpeTokenizer tokenizer;

        HyMtModel(File directory) throws Exception {
            tokenizer = ByteBpeTokenizer.load(new File(directory, "tokenizer.json"));
            session = createSession(new File(directory, "model_q4f16.onnx"));
        }

        String translateLine(String line, String source, String target) throws Exception {
            // Prompt templates from the tencent/HY-MT1.5-1.8B model card: a Chinese
            // instruction when Chinese is on either side, English otherwise, wrapped
            // in the model's chat template with a generation prompt.
            String instruction;
            if ("zh".equals(source) || "zh".equals(target)) {
                instruction = "将以下文本翻译为" + LANGUAGE_NAMES_ZH.get(target)
                        + "，注意只需要输出翻译后的结果，不要额外解释：\n\n" + line;
            } else {
                instruction = "Translate the following segment into "
                        + LANGUAGE_NAMES_EN.get(target)
                        + ", without additional explanation.\n\n" + line;
            }
            List<Integer> prompt = new ArrayList<>();
            prompt.add(HY_MT_BOS_ID);
            prompt.add(HY_MT_USER_ID);
            prompt.addAll(tokenizer.encode(instruction));
            prompt.add(HY_MT_ASSISTANT_ID);

            List<Integer> generated = new ArrayList<>();
            OrtSession.Result pastResult = null;
            try {
                Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
                long[] promptIds = new long[prompt.size()];
                long[] positions = new long[prompt.size()];
                long[] mask = new long[prompt.size()];
                for (int i = 0; i < prompt.size(); i++) {
                    promptIds[i] = prompt.get(i);
                    positions[i] = i;
                    mask[i] = 1;
                }
                inputs.put("input_ids", longTensor(promptIds, new long[]{1, promptIds.length}));
                inputs.put("attention_mask", longTensor(mask, new long[]{1, mask.length}));
                inputs.put("position_ids", longTensor(positions, new long[]{1, positions.length}));
                for (int layer = 0; layer < HY_MT_LAYERS; layer++) {
                    inputs.put("past_key_values." + layer + ".key", emptyFp16Past());
                    inputs.put("past_key_values." + layer + ".value", emptyFp16Past());
                }
                stage = "run";
                OrtSession.Result result;
                try {
                    result = session.run(inputs);
                } finally {
                    closeTensors(inputs);
                }
                pastResult = result;
                int next = pickNext(result, generated);
                int totalLength = prompt.size();
                while (next != HY_MT_EOS_ID && next != HY_MT_END_ID && next >= 0
                        && next < HY_MT_BOS_ID && generated.size() < MAX_HY_MT_TOKENS) {
                    generated.add(next);
                    totalLength++;
                    long[] stepMask = new long[totalLength];
                    Arrays.fill(stepMask, 1);
                    Map<String, OnnxTensor> stepInputs = new LinkedHashMap<>();
                    stepInputs.put("input_ids", longTensor(new long[]{next}, new long[]{1, 1}));
                    stepInputs.put("attention_mask",
                            longTensor(stepMask, new long[]{1, stepMask.length}));
                    stepInputs.put("position_ids",
                            longTensor(new long[]{totalLength - 1}, new long[]{1, 1}));
                    for (Map.Entry<String, OnnxValue> entry : pastResult) {
                        if (entry.getKey().startsWith("present.")) {
                            stepInputs.put("past_key_values."
                                            + entry.getKey().substring("present.".length()),
                                    (OnnxTensor) entry.getValue());
                        }
                    }
                    OrtSession.Result stepResult;
                    try {
                        stepResult = session.run(stepInputs);
                    } finally {
                        stepInputs.keySet().removeIf(
                                name -> name.startsWith("past_key_values."));
                        closeTensors(stepInputs);
                    }
                    pastResult.close();
                    pastResult = stepResult;
                    next = pickNext(stepResult, generated);
                }
            } finally {
                if (pastResult != null) {
                    pastResult.close();
                }
            }
            return tokenizer.decode(generated).trim();
        }

        private OnnxTensor emptyFp16Past() throws Exception {
            // The q4f16 export keeps its key/value cache in float16.
            ByteBuffer buffer = ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder());
            ShortBuffer shorts = buffer.asShortBuffer();
            return OnnxTensor.createTensor(environment, shorts,
                    new long[]{1, HY_MT_KV_HEADS, 0, HY_MT_HEAD_DIM},
                    OnnxJavaType.FLOAT16);
        }

        private int pickNext(OrtSession.Result result, List<Integer> generated)
                throws Exception {
            OnnxTensor logits = (OnnxTensor) result.get("logits")
                    .orElseThrow(() -> new IllegalStateException("No logits"));
            long[] shape = logits.getInfo().getShape();
            int sequence = (int) shape[1];
            int vocab = (int) shape[2];
            FloatBuffer buffer = logits.getFloatBuffer();
            int offset = (sequence - 1) * vocab;
            // The model's generation config recommends repetition_penalty 1.05;
            // decoding is otherwise greedy.
            boolean[] seen = new boolean[vocab];
            for (int id : generated) {
                if (id >= 0 && id < vocab) {
                    seen[id] = true;
                }
            }
            int best = -1;
            float bestValue = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < vocab; i++) {
                float value = buffer.get(offset + i);
                if (seen[i]) {
                    value = value > 0 ? value / 1.05f : value * 1.05f;
                }
                if (value > bestValue) {
                    bestValue = value;
                    best = i;
                }
            }
            return best;
        }

        @Override
        public void close() {
            closeQuietly(session);
        }
    }

    private static List<String> translateHyMt(Context context, List<String> lines,
                                              String source, String target) throws Exception {
        if (cachedHyMt == null) {
            File directory = modelDirectory(context, "hy_mt_1_5_1_8b");
            // WARNING: about 1.2 GB in total (model_q4f16.onnx_data alone is
            // 1,226,479,424 bytes). The external data file must keep the exact name
            // the graph references, next to the graph file.
            ensureModelFiles(directory, HY_MT_REPO, Arrays.asList(
                    new ModelFile("onnx/model_q4f16.onnx", "model_q4f16.onnx", 434623,
                            "573d0553d8dde814ef8e4f4af560723d9eab48df70fa3f808faca6a65e3701df"),
                    new ModelFile("onnx/model_q4f16.onnx_data", "model_q4f16.onnx_data",
                            1226479424,
                            "7f56462c56d1ba3102787951e81d8bfa8b642c96debe544cf8b3e0203008c502"),
                    new ModelFile("tokenizer.json", "tokenizer.json", 8672322,
                            "1b119fa76913d752f1003222865691e56f69fbff53b257acc10f8fd183d4f70b")));
            cachedHyMt = new HyMtModel(directory);
        }
        List<String> out = new ArrayList<>(lines.size());
        for (String line : lines) {
            if (line == null || line.trim().isEmpty()) {
                out.add(line == null ? "" : line);
            } else {
                out.add(cachedHyMt.translateLine(line.trim(), source, target));
            }
        }
        return out;
    }

    // ------------------------------------------------------------------
    // PLaMo 3 Translate 0.8B (decoder-only, PFML prompt) — Built with PLaMo
    // ------------------------------------------------------------------

    // Community q4f16 export of PFN's PLaMo 3 Translate 0.8B; the weights are
    // downloaded at runtime (never bundled) and pinned by size and SHA-256.
    private static final String PLAMO_REPO = "TeamFlaxia/plamo-3-translate-0.8b-onnx";
    private static final int PLAMO_BOS_ID = 1;   // <|plamo:bos|>
    private static final int PLAMO_EOS_ID = 2;   // <|plamo:eos|>
    private static final int PLAMO_TAG_ID = 16;  // <|plamo:tag|>
    private static final int PLAMO_KEY_ID = 17;  // <|plamo:key|>
    private static final int PLAMO_VAL_ID = 18;  // <|plamo:val|>
    private static final int PLAMO_MSG_ID = 19;  // <|plamo:msg|>
    private static final int PLAMO_LAYERS = 16;
    private static final int PLAMO_KV_HEADS = 1;
    private static final int PLAMO_HEAD_DIM = 128;

    /**
     * PLaMo language value for a normalized Morphe language code. Chinese is
     * spelled out as Simplified, the form the chat template documents
     * ({@code zh-hans}); the other codes are already valid PLaMo values.
     */
    static String plamoLanguage(String language) {
        return "zh".equals(language) ? "zh-hans" : language;
    }

    /**
     * The PFML prompt text for one line, exactly as the model's chat template
     * renders it (source language omitted when unknown). Kept next to
     * {@link #buildPlamoPrompt} so the two can be checked against each other.
     */
    static String buildPlamoPromptText(String line, @Nullable String source, String target) {
        StringBuilder prompt = new StringBuilder();
        prompt.append("<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation");
        prompt.append("<|plamo:tag|>input");
        if (source != null) {
            prompt.append("<|plamo:key|>lang<|plamo:val|>").append(plamoLanguage(source));
        }
        prompt.append("<|plamo:msg|>").append(line);
        prompt.append("<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>")
                .append(plamoLanguage(target));
        prompt.append("<|plamo:msg|>");
        return prompt.toString();
    }

    /**
     * Token ids for {@link #buildPlamoPromptText}: the special tokens are
     * inserted by id and the text between them is unigram-encoded, so a lyric
     * line containing the literal text of a special token is encoded as
     * ordinary text, never as the special token itself.
     */
    static List<Integer> buildPlamoPrompt(PlamoTokenizer tokenizer, String line,
                                          @Nullable String source, String target) {
        List<Integer> prompt = new ArrayList<>();
        prompt.add(PLAMO_BOS_ID);
        prompt.add(PLAMO_TAG_ID);
        prompt.addAll(tokenizer.encode("dataset"));
        prompt.add(PLAMO_MSG_ID);
        prompt.addAll(tokenizer.encode("translation"));
        prompt.add(PLAMO_TAG_ID);
        prompt.addAll(tokenizer.encode("input"));
        if (source != null) {
            prompt.add(PLAMO_KEY_ID);
            prompt.addAll(tokenizer.encode("lang"));
            prompt.add(PLAMO_VAL_ID);
            prompt.addAll(tokenizer.encode(plamoLanguage(source)));
        }
        prompt.add(PLAMO_MSG_ID);
        prompt.addAll(tokenizer.encode(line));
        prompt.add(PLAMO_TAG_ID);
        prompt.addAll(tokenizer.encode("output"));
        prompt.add(PLAMO_KEY_ID);
        prompt.addAll(tokenizer.encode("lang"));
        prompt.add(PLAMO_VAL_ID);
        prompt.addAll(tokenizer.encode(plamoLanguage(target)));
        prompt.add(PLAMO_MSG_ID);
        return prompt;
    }

    /** IEEE 754 half-precision bits to float, for the fp16 logits buffer. */
    static float halfToFloat(short bits) {
        int sign = (bits & 0x8000) << 16;
        int exponent = (bits >>> 10) & 0x1F;
        int fraction = bits & 0x3FF;
        if (exponent == 0) {
            if (fraction == 0) {
                return Float.intBitsToFloat(sign);
            }
            // Subnormal: normalize the fraction into a regular float.
            float value = fraction * 0x1.0p-24f;
            return sign == 0 ? value : -value;
        }
        if (exponent == 0x1F) {
            return Float.intBitsToFloat(sign | 0x7F800000 | (fraction << 13));
        }
        return Float.intBitsToFloat(sign | ((exponent + 112) << 23) | (fraction << 13));
    }

    private static final class PlamoModel implements AutoCloseable {
        final OrtSession session;
        final PlamoTokenizer tokenizer;

        PlamoModel(File directory) throws Exception {
            tokenizer = PlamoTokenizer.load(new File(directory, "tokenizer.json"));
            // BASIC_OPT instead of the ALL_OPT the other models use: this is a
            // single 706 MB q4f16 graph loaded inside the YouTube Music
            // process, and the heavier optimization passes are the part most
            // likely to spike load time and memory there. The MatMulNBits
            // kernels themselves are unaffected; whether ALL_OPT would be
            // faster at inference can only be settled on device.
            session = createSession(new File(directory, "model_q4f16.onnx"),
                    OrtSession.SessionOptions.OptLevel.BASIC_OPT);
        }

        String translateLine(String line, String source, String target) throws Exception {
            List<Integer> prompt = buildPlamoPrompt(tokenizer, line, source, target);
            List<Integer> generated = new ArrayList<>();
            OrtSession.Result pastResult = null;
            try {
                Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
                long[] promptIds = new long[prompt.size()];
                long[] mask = new long[prompt.size()];
                for (int i = 0; i < prompt.size(); i++) {
                    promptIds[i] = prompt.get(i);
                    mask[i] = 1;
                }
                inputs.put("input_ids", longTensor(promptIds, new long[]{1, promptIds.length}));
                inputs.put("attention_mask", longTensor(mask, new long[]{1, mask.length}));
                for (int layer = 0; layer < PLAMO_LAYERS; layer++) {
                    inputs.put("past_key_values." + layer + ".key", emptyFp16Past());
                    inputs.put("past_key_values." + layer + ".value", emptyFp16Past());
                }
                stage = "run";
                OrtSession.Result result;
                try {
                    result = session.run(inputs);
                } finally {
                    closeTensors(inputs);
                }
                pastResult = result;
                int next = pickNext(result);
                int totalLength = prompt.size();
                // Generation stops on bos/eos/tag; the observed stop token is
                // the tag that would open the next PFML section.
                while (next != PLAMO_BOS_ID && next != PLAMO_EOS_ID && next != PLAMO_TAG_ID
                        && next >= 0 && generated.size() < MAX_PLAMO_TOKENS) {
                    generated.add(next);
                    totalLength++;
                    long[] stepMask = new long[totalLength];
                    Arrays.fill(stepMask, 1);
                    Map<String, OnnxTensor> stepInputs = new LinkedHashMap<>();
                    stepInputs.put("input_ids", longTensor(new long[]{next}, new long[]{1, 1}));
                    stepInputs.put("attention_mask",
                            longTensor(stepMask, new long[]{1, stepMask.length}));
                    for (Map.Entry<String, OnnxValue> entry : pastResult) {
                        if (entry.getKey().startsWith("present.")) {
                            stepInputs.put("past_key_values."
                                            + entry.getKey().substring("present.".length()),
                                    (OnnxTensor) entry.getValue());
                        }
                    }
                    OrtSession.Result stepResult;
                    try {
                        stepResult = session.run(stepInputs);
                    } finally {
                        stepInputs.keySet().removeIf(
                                name -> name.startsWith("past_key_values."));
                        closeTensors(stepInputs);
                    }
                    pastResult.close();
                    pastResult = stepResult;
                    next = pickNext(stepResult);
                }
            } finally {
                if (pastResult != null) {
                    pastResult.close();
                }
            }
            return tokenizer.decode(generated).trim();
        }

        private OnnxTensor emptyFp16Past() throws Exception {
            // The q4f16 export keeps its key/value cache in float16, with a
            // single KV head per layer.
            ByteBuffer buffer = ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder());
            ShortBuffer shorts = buffer.asShortBuffer();
            return OnnxTensor.createTensor(environment, shorts,
                    new long[]{1, PLAMO_KV_HEADS, 0, PLAMO_HEAD_DIM},
                    OnnxJavaType.FLOAT16);
        }

        private int pickNext(OrtSession.Result result) throws Exception {
            OnnxTensor logits = (OnnxTensor) result.get("logits")
                    .orElseThrow(() -> new IllegalStateException("No logits"));
            long[] shape = logits.getInfo().getShape();
            int sequence = (int) shape[1];
            int vocab = (int) shape[2];
            // Unlike HY-MT, this export's logits are float16, so they come
            // back as a ShortBuffer of half-precision bits.
            ShortBuffer buffer = logits.getShortBuffer();
            int offset = (sequence - 1) * vocab;
            int best = -1;
            float bestValue = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < vocab; i++) {
                float value = halfToFloat(buffer.get(offset + i));
                if (value > bestValue) {
                    bestValue = value;
                    best = i;
                }
            }
            return best;
        }

        @Override
        public void close() {
            closeQuietly(session);
        }
    }

    private static List<String> translatePlamo(Context context, List<String> lines,
                                               String source, String target) throws Exception {
        if (cachedPlamo == null) {
            File directory = modelDirectory(context, "plamo_3_translate_0_8b");
            // WARNING: about 708 MB in total. Single-file graph, no external
            // data. Built with PLaMo; see the PLaMo Community License entry
            // in the licenses dialog.
            ensureModelFiles(directory, PLAMO_REPO, Arrays.asList(
                    new ModelFile("onnx/model_q4f16.onnx", "model_q4f16.onnx", 705701446,
                            "db40eff78ae6d0f1ea0a189b64c106e9f1b6d0b3a8565a00f36ee9a2be531cf8"),
                    new ModelFile("tokenizer.json", "tokenizer.json", 2568421,
                            "e41abbc78a12fd33420b099145a95e54afc8d2485af3528bed5f622fe3b36b1b")));
            cachedPlamo = new PlamoModel(directory);
        }
        List<String> out = new ArrayList<>(lines.size());
        for (String line : lines) {
            if (line == null || line.trim().isEmpty()) {
                out.add(line == null ? "" : line);
            } else {
                out.add(cachedPlamo.translateLine(line.trim(), source, target));
            }
        }
        return out;
    }

    // ------------------------------------------------------------------
    // SentencePiece models (unigram and BPE), parsed from protobuf
    // ------------------------------------------------------------------

    /**
     * Minimal SentencePiece model reader. Only the pieces, scores and types are read
     * from the protobuf; normalization approximates the models' nmt_nfkc spec with
     * Unicode NFKC, whitespace collapsing and the ▁ word marker, which matches
     * SentencePiece on ordinary lyric text.
     */
    static final class SpmModel {
        static final class Piece {
            final String text;
            final boolean unknown;

            Piece(String text, boolean unknown) {
                this.text = text;
                this.unknown = unknown;
            }
        }

        private static final int TYPE_NORMAL = 1;
        private static final int TYPE_USER_DEFINED = 4;

        private final String[] pieces;
        private final float[] scores;
        private final int[] types;
        private final Map<String, Integer> pieceToId;
        private final int maxPieceCodePoints;
        private final float minScore;

        private SpmModel(List<String> pieces, List<Float> scores, List<Integer> types) {
            this.pieces = pieces.toArray(new String[0]);
            this.scores = new float[scores.size()];
            this.types = new int[types.size()];
            pieceToId = new HashMap<>();
            int maxCodePoints = 1;
            float min = 0;
            for (int i = 0; i < pieces.size(); i++) {
                this.scores[i] = scores.get(i);
                this.types[i] = types.get(i);
                if (types.get(i) == TYPE_NORMAL || types.get(i) == TYPE_USER_DEFINED) {
                    pieceToId.putIfAbsent(pieces.get(i), i);
                    maxCodePoints = Math.max(maxCodePoints,
                            pieces.get(i).codePointCount(0, pieces.get(i).length()));
                    min = Math.min(min, scores.get(i));
                }
            }
            maxPieceCodePoints = maxCodePoints;
            minScore = min;
        }

        int pieceCount() {
            return pieces.length;
        }

        String piece(int id) {
            return pieces[id];
        }

        static SpmModel load(File file) throws Exception {
            stage = "tokenizer";
            byte[] data;
            try (InputStream input = new FileInputStream(file);
                 ByteArrayOutputStream output = new ByteArrayOutputStream()) {
                byte[] buffer = new byte[64 * 1024];
                int read;
                while ((read = input.read(buffer)) >= 0) {
                    output.write(buffer, 0, read);
                }
                data = output.toByteArray();
            }
            List<String> pieces = new ArrayList<>();
            List<Float> scores = new ArrayList<>();
            List<Integer> types = new ArrayList<>();
            ProtoReader reader = new ProtoReader(data, 0, data.length);
            while (reader.hasNext()) {
                int field = reader.nextField();
                if (field == 1) { // repeated SentencePiece pieces
                    ProtoReader piece = reader.readMessage();
                    String text = "";
                    float score = 0;
                    int type = TYPE_NORMAL;
                    while (piece.hasNext()) {
                        int pieceField = piece.nextField();
                        if (pieceField == 1) {
                            text = piece.readString();
                        } else if (pieceField == 2) {
                            score = piece.readFloat();
                        } else if (pieceField == 3) {
                            type = (int) piece.readVarint();
                        } else {
                            piece.skip();
                        }
                    }
                    pieces.add(text);
                    scores.add(score);
                    types.add(type);
                } else {
                    reader.skip();
                }
            }
            if (pieces.isEmpty()) {
                throw new IllegalStateException("No pieces in " + file);
            }
            return new SpmModel(pieces, scores, types);
        }

        /** nmt_nfkc-style normalization plus the ▁ dummy prefix SentencePiece adds. */
        static String normalize(String text) {
            String normalized = Normalizer.normalize(text, Normalizer.Form.NFKC);
            StringBuilder out = new StringBuilder(normalized.length() + 1);
            out.append('▁');
            boolean lastWasSpace = true;
            for (int i = 0; i < normalized.length(); i++) {
                char c = normalized.charAt(i);
                if (Character.isWhitespace(c) || Character.isSpaceChar(c)) {
                    if (!lastWasSpace) {
                        out.append('▁');
                        lastWasSpace = true;
                    }
                } else if (!Character.isISOControl(c)) {
                    out.append(c);
                    lastWasSpace = false;
                }
            }
            int length = out.length();
            if (length > 1 && out.charAt(length - 1) == '▁') {
                out.setLength(length - 1);
            }
            return out.toString();
        }

        /** Unigram (Viterbi) encoding, as used by the OPUS-MT Marian tokenizers. */
        List<Piece> encodeUnigram(String text) {
            String normalized = normalize(text);
            int[] codePoints = normalized.codePoints().toArray();
            int length = codePoints.length;
            // Char index of each code point boundary.
            int[] charIndex = new int[length + 1];
            for (int i = 0; i < length; i++) {
                charIndex[i + 1] = charIndex[i] + Character.charCount(codePoints[i]);
            }
            double[] bestScore = new double[length + 1];
            int[] bestLength = new int[length + 1];
            boolean[] bestUnknown = new boolean[length + 1];
            Arrays.fill(bestScore, Double.NEGATIVE_INFINITY);
            bestScore[0] = 0;
            for (int i = 0; i < length; i++) {
                if (bestScore[i] == Double.NEGATIVE_INFINITY) {
                    continue;
                }
                boolean matched = false;
                int maxLength = Math.min(maxPieceCodePoints, length - i);
                for (int pieceLength = 1; pieceLength <= maxLength; pieceLength++) {
                    String candidate = normalized.substring(
                            charIndex[i], charIndex[i + pieceLength]);
                    Integer id = pieceToId.get(candidate);
                    if (id == null) {
                        continue;
                    }
                    matched = true;
                    double score = bestScore[i] + scores[id];
                    if (score > bestScore[i + pieceLength]) {
                        bestScore[i + pieceLength] = score;
                        bestLength[i + pieceLength] = pieceLength;
                        bestUnknown[i + pieceLength] = false;
                    }
                }
                if (!matched) {
                    // Unknown code point: SentencePiece charges min_score - 10 and
                    // merges a run of unknowns into one piece (done below).
                    double score = bestScore[i] + minScore - 10;
                    if (score > bestScore[i + 1]) {
                        bestScore[i + 1] = score;
                        bestLength[i + 1] = 1;
                        bestUnknown[i + 1] = true;
                    }
                }
            }
            List<Piece> reversed = new ArrayList<>();
            for (int i = length; i > 0; ) {
                int pieceLength = Math.max(1, bestLength[i]);
                String piece = normalized.substring(charIndex[i - pieceLength], charIndex[i]);
                reversed.add(new Piece(piece, bestUnknown[i]));
                i -= pieceLength;
            }
            Collections.reverse(reversed);
            List<Piece> merged = new ArrayList<>(reversed.size());
            for (Piece piece : reversed) {
                int last = merged.size() - 1;
                if (piece.unknown && last >= 0 && merged.get(last).unknown) {
                    merged.set(last, new Piece(merged.get(last).text + piece.text, true));
                } else {
                    merged.add(piece);
                }
            }
            return merged;
        }

        /**
         * BPE encoding, as used by NLLB: start from single code points and repeatedly
         * merge the adjacent pair whose combined piece has the best (highest) score.
         * Unknown code points become {@code unkId} and never merge.
         */
        List<Integer> encodeBpe(String text, int unkId) {
            String normalized = normalize(text);
            List<String> symbols = new ArrayList<>();
            List<Boolean> unknown = new ArrayList<>();
            normalized.codePoints().forEach(codePoint -> {
                String symbol = new String(Character.toChars(codePoint));
                symbols.add(symbol);
                unknown.add(!pieceToId.containsKey(symbol));
            });
            while (symbols.size() > 1) {
                int bestIndex = -1;
                float bestScore = Float.NEGATIVE_INFINITY;
                for (int i = 0; i + 1 < symbols.size(); i++) {
                    if (unknown.get(i) || unknown.get(i + 1)) {
                        continue;
                    }
                    Integer id = pieceToId.get(symbols.get(i) + symbols.get(i + 1));
                    if (id != null && scores[id] > bestScore) {
                        bestScore = scores[id];
                        bestIndex = i;
                    }
                }
                if (bestIndex < 0) {
                    break;
                }
                symbols.set(bestIndex, symbols.get(bestIndex) + symbols.get(bestIndex + 1));
                symbols.remove(bestIndex + 1);
                unknown.remove(bestIndex + 1);
            }
            List<Integer> ids = new ArrayList<>(symbols.size());
            for (int i = 0; i < symbols.size(); i++) {
                ids.add(unknown.get(i) ? unkId : pieceToId.get(symbols.get(i)));
            }
            return ids;
        }
    }

    /** Tiny protobuf wire reader, enough for SentencePiece model files. */
    private static final class ProtoReader {
        private final byte[] data;
        private int position;
        private final int end;
        private int wireType;

        ProtoReader(byte[] data, int start, int end) {
            this.data = data;
            this.position = start;
            this.end = end;
        }

        boolean hasNext() {
            return position < end;
        }

        int nextField() {
            long key = readVarint();
            wireType = (int) (key & 7);
            return (int) (key >>> 3);
        }

        long readVarint() {
            long result = 0;
            int shift = 0;
            while (true) {
                int b = data[position++] & 0xFF;
                result |= (long) (b & 0x7F) << shift;
                if ((b & 0x80) == 0) {
                    return result;
                }
                shift += 7;
            }
        }

        float readFloat() {
            int bits = (data[position] & 0xFF)
                    | ((data[position + 1] & 0xFF) << 8)
                    | ((data[position + 2] & 0xFF) << 16)
                    | ((data[position + 3] & 0xFF) << 24);
            position += 4;
            return Float.intBitsToFloat(bits);
        }

        ProtoReader readMessage() {
            int length = (int) readVarint();
            ProtoReader message = new ProtoReader(data, position, position + length);
            position += length;
            return message;
        }

        String readString() {
            int length = (int) readVarint();
            String value = new String(data, position, length, StandardCharsets.UTF_8);
            position += length;
            return value;
        }

        void skip() {
            switch (wireType) {
                case 0:
                    readVarint();
                    break;
                case 1:
                    position += 8;
                    break;
                case 2:
                    int length = (int) readVarint();
                    position += length;
                    break;
                case 5:
                    position += 4;
                    break;
                default:
                    throw new IllegalStateException("Bad protobuf wire type " + wireType);
            }
        }
    }

    // ------------------------------------------------------------------
    // Byte-level BPE tokenizer (HY-MT tokenizer.json)
    // ------------------------------------------------------------------

    /**
     * The HY-MT tokenizer: split digits, CJK/kana runs and GPT-style chunks, map the
     * UTF-8 bytes through the GPT-2 byte alphabet, then BPE-merge by rank. The split
     * patterns are the ones in the model's tokenizer.json pre-tokenizer.
     */

    /**
     * M2M100 metaspace BPE tokenizer from tokenizer.json: whitespace split, each
     * word prefixed with the metaspace marker, then BPE merges over code points.
     * Unknown symbols become {@code <unk>}.
     */
    static final class MetaspaceBpeTokenizer {
        private final Map<String, Integer> vocab;
        private final Map<Integer, String> idToToken;
        private final Map<String, Integer> mergeRanks;

        private MetaspaceBpeTokenizer(Map<String, Integer> vocab,
                                      Map<String, Integer> mergeRanks) {
            this.vocab = vocab;
            this.mergeRanks = mergeRanks;
            idToToken = new HashMap<>();
            for (Map.Entry<String, Integer> entry : vocab.entrySet()) {
                idToToken.put(entry.getValue(), entry.getKey());
            }
        }

        static MetaspaceBpeTokenizer load(File file) throws Exception {
            stage = "tokenizer";
            JSONObject root = new JSONObject(readText(file));
            JSONObject model = root.getJSONObject("model");
            JSONObject vocabJson = model.getJSONObject("vocab");
            Map<String, Integer> vocab = new HashMap<>();
            JSONArray names = vocabJson.names();
            for (int i = 0; names != null && i < names.length(); i++) {
                String token = names.getString(i);
                vocab.put(token, vocabJson.getInt(token));
            }
            Map<String, Integer> mergeRanks = new HashMap<>();
            JSONArray merges = model.getJSONArray("merges");
            for (int i = 0; i < merges.length(); i++) {
                Object merge = merges.get(i);
                String left;
                String right;
                if (merge instanceof JSONArray) {
                    JSONArray pair = (JSONArray) merge;
                    left = pair.getString(0);
                    right = pair.getString(1);
                } else {
                    String pair = merge.toString();
                    int space = pair.indexOf(' ');
                    left = pair.substring(0, space);
                    right = pair.substring(space + 1);
                }
                mergeRanks.put(left + '\0' + right, i);
            }
            return new MetaspaceBpeTokenizer(vocab, mergeRanks);
        }

        List<Integer> encode(String text) {
            List<Integer> ids = new ArrayList<>();
            for (String word : text.split("\\s+")) {
                if (word.isEmpty()) {
                    continue;
                }
                String prefixed = "\u2581" + word;
                List<String> symbols = new ArrayList<>();
                prefixed.codePoints().forEach(codePoint ->
                        symbols.add(new String(Character.toChars(codePoint))));
                while (symbols.size() > 1) {
                    int bestIndex = -1;
                    int bestRank = Integer.MAX_VALUE;
                    for (int i = 0; i + 1 < symbols.size(); i++) {
                        Integer rank = mergeRanks.get(symbols.get(i) + '\0' + symbols.get(i + 1));
                        if (rank != null && rank < bestRank) {
                            bestRank = rank;
                            bestIndex = i;
                        }
                    }
                    if (bestIndex < 0) {
                        break;
                    }
                    symbols.set(bestIndex, symbols.get(bestIndex) + symbols.get(bestIndex + 1));
                    symbols.remove(bestIndex + 1);
                }
                for (String symbol : symbols) {
                    Integer id = vocab.get(symbol);
                    ids.add(id != null ? id : M2M100_UNK_ID);
                }
            }
            return ids;
        }

        @Nullable
        String piece(int id) {
            return idToToken.get(id);
        }
    }

    static final class ByteBpeTokenizer {
        private static final Pattern DIGITS = Pattern.compile("\\p{N}{1,3}",
                Pattern.UNICODE_CHARACTER_CLASS);
        private static final Pattern CJK = Pattern.compile(
                "[一-龥\\u3040-ゟ゠-ヿ]+", Pattern.UNICODE_CHARACTER_CLASS);
        private static final Pattern GPT_CHUNK = Pattern.compile(
                "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+"
                        + "|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
                        + "| ?[\\p{P}\\p{S}]+[\\r\\n]*"
                        + "|\\s*[\\r\\n]+"
                        + "|\\s+(?!\\S)"
                        + "|\\s+",
                Pattern.UNICODE_CHARACTER_CLASS);

        private final Map<String, Integer> vocab;
        private final Map<Integer, String> idToToken;
        private final Map<String, Integer> mergeRanks;
        private final char[] byteToChar = new char[256];
        private final Map<Character, Integer> charToByte = new HashMap<>();

        private ByteBpeTokenizer(Map<String, Integer> vocab,
                                 Map<String, Integer> mergeRanks) {
            this.vocab = vocab;
            this.mergeRanks = mergeRanks;
            idToToken = new HashMap<>();
            for (Map.Entry<String, Integer> entry : vocab.entrySet()) {
                idToToken.put(entry.getValue(), entry.getKey());
            }
            // GPT-2 byte alphabet: printable bytes map to themselves, the rest to
            // code points from 256 up.
            boolean[] printable = new boolean[256];
            for (int b = '!'; b <= '~'; b++) printable[b] = true;
            for (int b = 0xA1; b <= 0xAC; b++) printable[b] = true;
            for (int b = 0xAE; b <= 0xFF; b++) printable[b] = true;
            int next = 256;
            for (int b = 0; b < 256; b++) {
                byteToChar[b] = (char) (printable[b] ? b : next++);
                charToByte.put(byteToChar[b], b);
            }
        }

        static ByteBpeTokenizer load(File file) throws Exception {
            stage = "tokenizer";
            JSONObject root = new JSONObject(readText(file));
            JSONObject model = root.getJSONObject("model");
            JSONObject vocabJson = model.getJSONObject("vocab");
            Map<String, Integer> vocab = new HashMap<>();
            JSONArray names = vocabJson.names();
            for (int i = 0; names != null && i < names.length(); i++) {
                String token = names.getString(i);
                vocab.put(token, vocabJson.getInt(token));
            }
            Map<String, Integer> mergeRanks = new HashMap<>();
            JSONArray merges = model.getJSONArray("merges");
            for (int i = 0; i < merges.length(); i++) {
                Object merge = merges.get(i);
                String left;
                String right;
                if (merge instanceof JSONArray) {
                    JSONArray pair = (JSONArray) merge;
                    left = pair.getString(0);
                    right = pair.getString(1);
                } else {
                    String pair = merge.toString();
                    int space = pair.indexOf(' ');
                    left = pair.substring(0, space);
                    right = pair.substring(space + 1);
                }
                mergeRanks.put(left + '\0' + right, i);
            }
            return new ByteBpeTokenizer(vocab, mergeRanks);
        }

        List<Integer> encode(String text) {
            List<String> chunks = Collections.singletonList(text);
            chunks = splitIsolated(chunks, DIGITS);
            chunks = splitIsolated(chunks, CJK);
            chunks = splitIsolated(chunks, GPT_CHUNK);
            List<Integer> ids = new ArrayList<>();
            for (String chunk : chunks) {
                if (chunk.isEmpty()) {
                    continue;
                }
                byte[] bytes = chunk.getBytes(StandardCharsets.UTF_8);
                List<String> symbols = new ArrayList<>(bytes.length);
                for (byte b : bytes) {
                    symbols.add(String.valueOf(byteToChar[b & 0xFF]));
                }
                while (symbols.size() > 1) {
                    int bestIndex = -1;
                    int bestRank = Integer.MAX_VALUE;
                    for (int i = 0; i + 1 < symbols.size(); i++) {
                        Integer rank = mergeRanks.get(symbols.get(i) + '\0' + symbols.get(i + 1));
                        if (rank != null && rank < bestRank) {
                            bestRank = rank;
                            bestIndex = i;
                        }
                    }
                    if (bestIndex < 0) {
                        break;
                    }
                    symbols.set(bestIndex, symbols.get(bestIndex) + symbols.get(bestIndex + 1));
                    symbols.remove(bestIndex + 1);
                }
                for (String symbol : symbols) {
                    Integer id = vocab.get(symbol);
                    if (id != null) {
                        ids.add(id);
                    }
                }
            }
            return ids;
        }

        private static List<String> splitIsolated(List<String> chunks, Pattern pattern) {
            List<String> out = new ArrayList<>();
            for (String chunk : chunks) {
                Matcher matcher = pattern.matcher(chunk);
                int last = 0;
                while (matcher.find()) {
                    if (matcher.start() > last) {
                        out.add(chunk.substring(last, matcher.start()));
                    }
                    out.add(matcher.group());
                    last = matcher.end();
                }
                if (last < chunk.length()) {
                    out.add(chunk.substring(last));
                }
            }
            return out;
        }

        String decode(List<Integer> ids) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            for (int id : ids) {
                String token = idToToken.get(id);
                if (token == null) {
                    continue;
                }
                for (int i = 0; i < token.length(); i++) {
                    Integer b = charToByte.get(token.charAt(i));
                    if (b != null) {
                        bytes.write(b);
                    }
                }
            }
            return new String(bytes.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    // ------------------------------------------------------------------
    // Unigram tokenizer with byte fallback (PLaMo tokenizer.json)
    // ------------------------------------------------------------------

    /**
     * The PLaMo tokenizer: unigram (Viterbi) over the {@code [piece, score]}
     * vocab array in tokenizer.json, on the raw text — there is no normalizer
     * or pre-tokenizer, spaces are literal pieces, and no dummy prefix is
     * added. A code point can always fall back to its UTF-8 bytes as
     * {@code <0xXX>} pieces at a flat penalty, which is how most hangul
     * syllables (only a few hundred are in the vocab) are encoded. Special
     * pieces ({@code <|plamo:...}) never match during encoding; the prompt
     * builder inserts them by id.
     */
    static final class PlamoTokenizer {
        /** Score charged for one byte-fallback code point, however many bytes. */
        private static final double BYTE_FALLBACK_SCORE = -20.0;

        private final String[] pieces;
        private final double[] scores;
        private final Map<String, Integer> pieceToId;
        private final int[] bytePieceIds = new int[256];
        private final int[] pieceByteValue;
        private final int maxPieceCodePoints;

        private PlamoTokenizer(List<String> pieces, List<Double> scores) {
            this.pieces = pieces.toArray(new String[0]);
            this.scores = new double[scores.size()];
            pieceToId = new HashMap<>();
            pieceByteValue = new int[pieces.size()];
            Arrays.fill(bytePieceIds, -1);
            Arrays.fill(pieceByteValue, -1);
            int maxCodePoints = 1;
            for (int i = 0; i < pieces.size(); i++) {
                String piece = pieces.get(i);
                this.scores[i] = scores.get(i);
                int byteValue = bytePieceValue(piece);
                if (byteValue >= 0) {
                    bytePieceIds[byteValue] = i;
                    pieceByteValue[i] = byteValue;
                } else {
                    maxCodePoints = Math.max(maxCodePoints,
                            piece.codePointCount(0, piece.length()));
                }
                if (!piece.startsWith("<|plamo:")) {
                    pieceToId.putIfAbsent(piece, i);
                }
            }
            maxPieceCodePoints = maxCodePoints;
        }

        /** The byte a {@code <0xXX>} piece stands for, or -1 for other pieces. */
        private static int bytePieceValue(String piece) {
            if (piece.length() != 6 || !piece.startsWith("<0x") || piece.charAt(5) != '>') {
                return -1;
            }
            int high = Character.digit(piece.charAt(3), 16);
            int low = Character.digit(piece.charAt(4), 16);
            return high < 0 || low < 0 ? -1 : (high << 4) | low;
        }

        static PlamoTokenizer load(File file) throws Exception {
            stage = "tokenizer";
            JSONObject root = new JSONObject(readText(file));
            JSONArray vocab = root.getJSONObject("model").getJSONArray("vocab");
            List<String> pieces = new ArrayList<>(vocab.length());
            List<Double> scores = new ArrayList<>(vocab.length());
            for (int i = 0; i < vocab.length(); i++) {
                JSONArray entry = vocab.getJSONArray(i);
                pieces.add(entry.getString(0));
                scores.add(entry.getDouble(1));
            }
            if (pieces.isEmpty()) {
                throw new IllegalStateException("No pieces in " + file);
            }
            return new PlamoTokenizer(pieces, scores);
        }

        List<Integer> encode(String text) {
            int[] codePoints = text.codePoints().toArray();
            int length = codePoints.length;
            // Char index of each code point boundary.
            int[] charIndex = new int[length + 1];
            for (int i = 0; i < length; i++) {
                charIndex[i + 1] = charIndex[i] + Character.charCount(codePoints[i]);
            }
            double[] bestScore = new double[length + 1];
            int[] backPosition = new int[length + 1];
            List<List<Integer>> backIds = new ArrayList<>(length + 1);
            Arrays.fill(bestScore, Double.NEGATIVE_INFINITY);
            bestScore[0] = 0;
            for (int i = 0; i <= length; i++) {
                backIds.add(null);
            }
            for (int i = 0; i < length; i++) {
                if (bestScore[i] == Double.NEGATIVE_INFINITY) {
                    continue;
                }
                int maxLength = Math.min(maxPieceCodePoints, length - i);
                for (int pieceLength = 1; pieceLength <= maxLength; pieceLength++) {
                    String candidate = text.substring(
                            charIndex[i], charIndex[i + pieceLength]);
                    Integer id = pieceToId.get(candidate);
                    if (id == null) {
                        continue;
                    }
                    double score = bestScore[i] + scores[id];
                    if (score > bestScore[i + pieceLength]) {
                        bestScore[i + pieceLength] = score;
                        backPosition[i + pieceLength] = i;
                        backIds.set(i + pieceLength, Collections.singletonList(id));
                    }
                }
                // Byte fallback for this code point, always available and
                // considered after the pieces, so a piece wins an exact tie.
                double score = bestScore[i] + BYTE_FALLBACK_SCORE;
                if (score > bestScore[i + 1]) {
                    byte[] bytes = new String(Character.toChars(codePoints[i]))
                            .getBytes(StandardCharsets.UTF_8);
                    List<Integer> ids = new ArrayList<>(bytes.length);
                    for (byte b : bytes) {
                        ids.add(bytePieceIds[b & 0xFF]);
                    }
                    bestScore[i + 1] = score;
                    backPosition[i + 1] = i;
                    backIds.set(i + 1, ids);
                }
            }
            List<List<Integer>> reversed = new ArrayList<>();
            for (int i = length; i > 0; i = backPosition[i]) {
                reversed.add(backIds.get(i));
            }
            Collections.reverse(reversed);
            List<Integer> ids = new ArrayList<>();
            for (List<Integer> part : reversed) {
                ids.addAll(part);
            }
            return ids;
        }

        String decode(List<Integer> ids) {
            StringBuilder out = new StringBuilder();
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            for (int id : ids) {
                if (id < 0 || id >= pieces.length) {
                    continue;
                }
                int byteValue = pieceByteValue[id];
                if (byteValue >= 0) {
                    bytes.write(byteValue);
                    continue;
                }
                if (bytes.size() > 0) {
                    out.append(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
                    bytes.reset();
                }
                // Special tokens are structure, not translation text.
                if (!pieces[id].startsWith("<|plamo:")) {
                    out.append(pieces[id]);
                }
            }
            if (bytes.size() > 0) {
                out.append(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
            }
            return out.toString();
        }
    }
}
