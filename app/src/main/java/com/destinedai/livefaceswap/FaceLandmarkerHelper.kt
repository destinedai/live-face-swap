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
 *  - an IMAGE instance, created lazily, for recognising the face in the
 *    uploaded photo.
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

    /** True once the live-stream landmarker is ready. */
    val isReady: Boolean get() = liveLandmarker != null

    /**
     * Creates the live-stream landmarker. Call from a background thread —
     * model loading can take a few hundred milliseconds.
     * Returns true on success.
     */
    fun setupLive(): Boolean {
        if (liveLandmarker != null) return true
        liveLandmarker = createLandmarker(RunningMode.LIVE_STREAM)
        return liveLandmarker != null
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
                    .setMinFaceDetectionConfidence(0.5f)
                    .setMinFacePresenceConfidence(0.5f)
                    .setMinTrackingConfidence(0.5f)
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
        val faces = result.faceLandmarks()
        if (faces.isEmpty()) {
            onLiveResult(null, 0, 0)
            return
        }
        val points = faces[0]
        val flat = FloatArray(points.size * 2)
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
            imageLandmarker = createLandmarker(RunningMode.IMAGE)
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
