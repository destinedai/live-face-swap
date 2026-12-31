package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult

/**
 * Owns the two MediaPipe FaceLandmarker instances:
 *
 *  - a LIVE_STREAM instance for camera frames (async, results via listener),
 *  - an IMAGE instance for recognising the face in the uploaded photo.
 *
 * Both are created and warmed up at app start (see [warmUp]) so the first
 * photo upload never pays model-load / GPU-shader-compile cost — upload to
 * live swap is then just decode + one inference, milliseconds-scale.
 *
 * Both run fully on-device with the bundled `face_landmarker.task` model.
 * The GPU delegate is tried first (fastest on most phones) and we fall back
 * to CPU automatically if GPU initialisation fails on a particular device.
 *
 * Landmarks are handed out as a flat [FloatArray] of normalised x,y pairs
 * (478 points), which keeps the per-frame path allocation-light.
 */
class FaceLandmarkerHelper(
    private val context: Context,
    private val onLiveResult: (landmarks: FloatArray?, imageWidth: Int, imageHeight: Int) -> Unit,
    private val onError: (message: String) -> Unit
) {
    private var liveLandmarker: FaceLandmarker? = null
    private var imageLandmarker: FaceLandmarker? = null
    private var lastTimestampMs = 0L

    /** Guards landmarker creation so warm-up and a fast first upload race safely. */
    private val createLock = Any()

    /** Reused per-frame landmark buffer — no allocation in the hot path.
     *  Safe because the result callback consumes it synchronously. */
    private var liveFlat = FloatArray(0)

    // Rolling live-inference timing, logged periodically for device tests.
    private var inferenceCount = 0L
    private var inferenceTotalMs = 0L
    private var inferenceMaxMs = 0L

    /** True once the live-stream landmarker is ready. */
    val isReady: Boolean get() = liveLandmarker != null

    /**
     * Creates the live-stream landmarker. Call from a background thread —
     * model loading can take a few hundred milliseconds.
     * Returns true on success.
     */
    fun setupLive(): Boolean {
        if (liveLandmarker != null) return true
        synchronized(createLock) {
            if (liveLandmarker == null) {
                liveLandmarker = createLandmarker(RunningMode.LIVE_STREAM)
            }
        }
        return liveLandmarker != null
    }

    /**
     * Creates BOTH landmarkers and runs one tiny throwaway inference on
     * each, so model loading and GPU shader compilation happen at app
     * start in the background — not when she uploads her first photo.
     * Call from a background thread. Returns true if live tracking is ready.
     */
    fun warmUp(): Boolean {
        val started = SystemClock.uptimeMillis()
        val liveOk = setupLive()
        synchronized(createLock) {
            if (imageLandmarker == null) {
                imageLandmarker = createLandmarker(RunningMode.IMAGE)
            }
        }
        // Compile the inference path now with a tiny blank frame. The
        // IMAGE result is discarded; the LIVE_STREAM one reports "no
        // face", which the UI already handles gracefully.
        try {
            val blank = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
            imageLandmarker?.detect(BitmapImageBuilder(blank).build())
            detectLive(blank)
            blank.recycle()
        } catch (t: Throwable) {
            Log.w(TAG, "Warm-up inference failed (non-fatal)", t)
        }
        Log.i(
            TAG,
            "Warm-up done in ${SystemClock.uptimeMillis() - started}ms " +
                "(live=$liveOk, image=${imageLandmarker != null})"
        )
        return liveOk
    }

    private fun createLandmarker(mode: RunningMode): FaceLandmarker? {
        // GPU first for speed, CPU as a safe fallback.
        for (delegate in listOf(Delegate.GPU, Delegate.CPU)) {
            try {
                val baseOptions = BaseOptions.builder()
                    .setModelAssetPath(MODEL_ASSET)
                    .setDelegate(delegate)
                    .build()
                val optionsBuilder = FaceLandmarker.FaceLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(mode)
                    .setNumFaces(1)
                    // Slightly below the 0.5 defaults: reacquires the face
                    // a frame sooner after it leaves/returns, while still
                    // rejecting background false locks in practice.
                    .setMinFaceDetectionConfidence(0.45f)
                    .setMinFacePresenceConfidence(0.45f)
                    .setMinTrackingConfidence(0.45f)
                if (mode == RunningMode.LIVE_STREAM) {
                    optionsBuilder
                        .setResultListener { result, _ -> handleLiveResult(result) }
                        .setErrorListener { error ->
                            Log.e(TAG, "FaceLandmarker error", error)
                            onError(error.message ?: "Face tracking error")
                        }
                }
                val landmarker = FaceLandmarker.createFromOptions(context, optionsBuilder.build())
                Log.i(TAG, "FaceLandmarker ready (mode=$mode, delegate=$delegate)")
                return landmarker
            } catch (t: Throwable) {
                Log.w(TAG, "FaceLandmarker init failed (mode=$mode, delegate=$delegate)", t)
            }
        }
        return null
    }

    private fun handleLiveResult(result: FaceLandmarkerResult) {
        // Inference latency: frame timestamp -> result delivered. Logged
        // as a rolling average so a device test can report real numbers
        // from logcat (tag FaceLandmarkerHelper) with no debug UI.
        val inferenceMs = SystemClock.uptimeMillis() - result.timestampMs()
        if (inferenceMs in 0..1000) {
            inferenceCount++
            inferenceTotalMs += inferenceMs
            if (inferenceMs > inferenceMaxMs) inferenceMaxMs = inferenceMs
            if (inferenceCount % 90L == 0L) {
                Log.i(
                    TAG,
                    "Live inference avg ${inferenceTotalMs / inferenceCount}ms " +
                        "max ${inferenceMaxMs}ms over $inferenceCount frames"
                )
            }
        }
        val faces = result.faceLandmarks()
        if (faces.isEmpty()) {
            onLiveResult(null, 0, 0)
            return
        }
        val points = faces[0]
        if (liveFlat.size != points.size * 2) liveFlat = FloatArray(points.size * 2)
        val flat = liveFlat
        for (i in points.indices) {
            flat[i * 2] = points[i].x()
            flat[i * 2 + 1] = points[i].y()
        }
        // Image dimensions are supplied by the caller via the last frame size;
        // the result itself does not carry them, so MainActivity tracks them.
        onLiveResult(flat, lastFrameWidth, lastFrameHeight)
    }

    @Volatile
    private var lastFrameWidth = 0

    @Volatile
    private var lastFrameHeight = 0

    /**
     * Sends one upright camera frame for live tracking. [bitmap] must already
     * be rotated upright (and mirrored for the front camera) so landmark
     * coordinates line up with what the preview shows. The bitmap must not be
     * recycled or overwritten immediately — callers use a small pool.
     */
    fun detectLive(bitmap: Bitmap) {
        val landmarker = liveLandmarker ?: return
        lastFrameWidth = bitmap.width
        lastFrameHeight = bitmap.height
        // MediaPipe requires strictly increasing timestamps in live-stream mode.
        var timestamp = SystemClock.uptimeMillis()
        if (timestamp <= lastTimestampMs) timestamp = lastTimestampMs + 1
        lastTimestampMs = timestamp
        try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            landmarker.detectAsync(mpImage, timestamp)
        } catch (t: Throwable) {
            Log.w(TAG, "detectAsync failed", t)
        }
    }

    /**
     * Recognises the face in an uploaded photo. Blocking — call from a
     * background thread. Returns flat normalised landmarks, or null if no
     * face was found (or the model could not start).
     */
    fun detectInPhoto(bitmap: Bitmap): FloatArray? {
        if (imageLandmarker == null) {
            synchronized(createLock) {
                if (imageLandmarker == null) {
                    imageLandmarker = createLandmarker(RunningMode.IMAGE)
                }
            }
        }
        val landmarker = imageLandmarker ?: return null
        return try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val result = landmarker.detect(mpImage)
            val faces = result.faceLandmarks()
            if (faces.isEmpty()) {
                null
            } else {
                val points = faces[0]
                FloatArray(points.size * 2).also { flat ->
                    for (i in points.indices) {
                        flat[i * 2] = points[i].x()
                        flat[i * 2 + 1] = points[i].y()
                    }
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Photo face detection failed", t)
            null
        }
    }

    fun close() {
        try {
            liveLandmarker?.close()
        } catch (t: Throwable) {
            Log.w(TAG, "Error closing live landmarker", t)
        }
        try {
            imageLandmarker?.close()
        } catch (t: Throwable) {
            Log.w(TAG, "Error closing image landmarker", t)
        }
        liveLandmarker = null
        imageLandmarker = null
    }

    companion object {
        private const val TAG = "FaceLandmarkerHelper"
        private const val MODEL_ASSET = "face_landmarker.task"
    }
}
