import java.io.File
import java.net.URL
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.destinedai.livefaceswap"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "com.destinedai.livefaceswap"
        minSdk = 26
        targetSdk = 35
        versionCode = 7
        versionName = "1.4.1"

        // MediaPipe ships native libraries for these ABIs. Restricting to them
        // keeps the APK as small as possible without losing real devices.
        ndk {
            abiFilters += listOf("armeabi-v7a", "arm64-v8a", "x86", "x86_64")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            versionNameSuffix = "-debug"
        }
    }

    buildFeatures {
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
        }
    }

    lint {
        // Fail the build on real errors, but do not block on style warnings.
        abortOnError = true
        checkReleaseBuilds = false
    }
}

tasks.withType<Test>().configureEach {
    // Test workers talk to Gradle over a localhost socket; preferring IPv4
    // avoids worker-connection failures on hosts with broken IPv6 loopback.
    jvmArgs("-Djava.net.preferIPv4Stack=true")
    // Robolectric downloads its android-all runtime at test time; forward
    // any proxy configured for Gradle so that fetch works behind a
    // corporate/sandbox proxy too. No-op when unset (CI).
    for (key in listOf(
        "http.proxyHost", "http.proxyPort", "http.proxyUser",
        "http.proxyPassword", "https.proxyHost", "https.proxyPort",
        "https.proxyUser", "https.proxyPassword"
    )) {
        System.getProperty(key)?.let { systemProperty(key, it) }
    }
    // Offline Robolectric runtime when pre-downloaded locally (sandbox
    // use); CI simply downloads it as usual.
    System.getenv("ROBOLECTRIC_DEPENDENCY_DIR")?.let { dir ->
        systemProperty("robolectric.offline", "true")
        systemProperty("robolectric.dependency.dir", dir)
    }
}


// Some transitive dependencies still reference the old multiplatform
// coroutines-core artifact, which duplicates classes in coroutines-core-jvm.
// Substitute it so there is exactly one copy on the classpath.
configurations.configureEach {
    resolutionStrategy.dependencySubstitution {
        substitute(module("org.jetbrains.kotlinx:kotlinx-coroutines-core"))
            .using(module("org.jetbrains.kotlinx:kotlinx-coroutines-core-jvm:1.7.3"))
            .because("Avoid duplicate coroutines classes from legacy transitive dependencies")
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.exifinterface:exifinterface:1.3.7")

    // CameraX: preview + frame analysis.
    val cameraXVersion = "1.4.1"
    implementation("androidx.camera:camera-core:$cameraXVersion")
    implementation("androidx.camera:camera-camera2:$cameraXVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraXVersion")
    implementation("androidx.camera:camera-view:$cameraXVersion")

    // MediaPipe Tasks Vision: on-device FaceLandmarker (478 landmarks).
    implementation("com.google.mediapipe:tasks-vision:0.10.21")

    testImplementation("junit:junit:4.13.2")
    // JVM activity tests: the sandbox has no KVM, so no emulator can boot
    // here; Robolectric exercises the real activity/UI code paths instead.
    testImplementation("org.robolectric:robolectric:4.14.1")
    testImplementation("androidx.test:core-ktx:1.6.1")
}

/**
 * The FaceLandmarker model (~3.7 MB) is a binary asset, so it is not stored in
 * git. It is downloaded once from Google's official MediaPipe model storage
 * before the first build and then bundled into the APK, so the installed app
 * works fully offline and no photo or video ever leaves the phone.
 */
val faceModelFile = layout.projectDirectory.file("src/main/assets/face_landmarker.task")

/** SHA-256 of the pinned MediaPipe float16 FaceLandmarker model. */
val faceModelSha256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

fun sha256(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val read = input.read(buffer)
            if (read <= 0) break
            digest.update(buffer, 0, read)
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}

val downloadFaceModel by tasks.registering {
    description = "Downloads and checksum-verifies the FaceLandmarker model into assets."
    outputs.file(faceModelFile)
    // Re-run when the bundled model is missing OR corrupt/truncated: the old
    // onlyIf(!exists) bundled a broken model forever.
    onlyIf {
        val file = faceModelFile.asFile
        !file.exists() || sha256(file) != faceModelSha256
    }
    doLast {
        val target = faceModelFile.asFile
        target.parentFile.mkdirs()
        val url = URL(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/" +
                "face_landmarker/float16/1/face_landmarker.task"
        )
        logger.lifecycle("Downloading FaceLandmarker model to ${target.path} …")
        // Download to a temp file, verify, then atomically replace: an
        // interrupted download can never leave a truncated model bundled.
        val temp = File(target.parentFile, target.name + ".tmp")
        val connection = url.openConnection().apply {
            connectTimeout = 30_000
            readTimeout = 60_000
        }
        connection.getInputStream().use { input ->
            temp.outputStream().use { output -> input.copyTo(output) }
        }
        val actual = sha256(temp)
        if (actual != faceModelSha256) {
            temp.delete()
            throw GradleException(
                "FaceLandmarker model checksum mismatch: expected " +
                    "$faceModelSha256, got $actual"
            )
        }
        if (!temp.renameTo(target)) {
            temp.copyTo(target, overwrite = true)
            temp.delete()
        }
    }
}
tasks.named("preBuild") { dependsOn(downloadFaceModel) }
