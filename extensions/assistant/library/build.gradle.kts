import com.android.build.api.dsl.LibraryExtension

plugins {
    alias(libs.plugins.android.library)
}

configure<LibraryExtension> {
    namespace = "app.morphe.extension.assistant"
    compileSdk = 37

    defaultConfig {
        minSdk = 26
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

// Downloads the Foxlet release AAR and extracts classes.jar (SHA-256 checked).
val foxletClassesJar = layout.buildDirectory.file("foxlet/foxlet-v0.5.0-classes.jar")
val downloadFoxletClasses by tasks.registering {
    val output = foxletClassesJar
    outputs.file(output)
    doLast {
        val aarUrl = "https://github.com/yinvoke/foxlet-translate/releases/download/"
                + "v0.5.0/foxlet-v0.5.0.aar"
        val target = output.get().asFile
        target.parentFile.mkdirs()
        val connection = java.net.URI(aarUrl).toURL().openConnection()
        connection.connectTimeout = 30_000
        connection.readTimeout = 60_000
        var found = false
        java.util.zip.ZipInputStream(connection.getInputStream()).use { zip ->
            var entry = zip.nextEntry
            while (entry != null) {
                if (entry.name == "classes.jar") {
                    target.outputStream().use { zip.copyTo(it) }
                    found = true
                    break
                }
                entry = zip.nextEntry
            }
        }
        check(found) { "classes.jar not found in Foxlet AAR" }
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        target.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            var read = input.read(buffer)
            while (read >= 0) {
                digest.update(buffer, 0, read)
                read = input.read(buffer)
            }
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it) }
        check(actual == "5d62f7b3868412ea33add9ed862e5e2c0c880cd78a0159221a4f5fc63d36520b") { "Foxlet classes.jar SHA-256 mismatch: $actual" }
    }
}
tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>().configureEach {
    dependsOn(downloadFoxletClasses)
}
tasks.withType<JavaCompile>().configureEach {
    dependsOn(downloadFoxletClasses)
}

dependencies {
    implementation(libs.mlkit.genai.prompt) {
        exclude(group = "androidx.appcompat")
    }
    // On-device lyric translation. The native library is downloaded with the language
    // model, see LyricsTranslateBridge.
    implementation(libs.mlkit.translate) {
        exclude(group = "androidx.appcompat")
    }
    // On-device lyric translation with Bergamot (Firefox Translations) through Foxlet.
    // Foxlet is not on Maven Central or JitPack, so its v0.5.0 release AAR is downloaded
    // at build time and only classes.jar is used; the native libraries are downloaded
    // from that AAR on first use, see LyricsBergamotBridge.
    implementation(files(foxletClassesJar))
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.concurrent.futures)
    // On-device lyric translation with ONNX models. The native libraries are downloaded
    // with the model, see LyricsOnnxTranslateBridge.
    implementation(libs.onnxruntime.android)
    // The native library is downloaded with the search model, see AssistantLocalModel.
    implementation(libs.litertlm.android) {
        // Only used for function calling tools, which the assistant does not pass.
        exclude(group = "org.jetbrains.kotlin", module = "kotlin-reflect")
    }
    compileOnly(libs.annotation)
    compileOnly(project(":extensions:shared:library"))
    compileOnly(libs.morphe.extensions.library)
}

