package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max

/** Outcome of recognising the face in an uploaded photo. */
sealed class PhotoDetectionResult {
    /** Face found; [strategy] names the variant that worked (for logs). */
    data class Found(val landmarks: FloatArray, val strategy: String) : PhotoDetectionResult()

    /** Model ran on every variant and found no face. Caller uses fallback alignment. */
    object NoFace : PhotoDetectionResult()

    /** Model could not start/run at all — a different error from "no face". */
    object ModelUnavailable : PhotoDetectionResult()
}

/**
 * Owns the two MediaPipe FaceLandmarker instances:
 *
 *  - a LIVE_STREAM instance for camera frames (async, results via listener),
 *  - an IMAGE instance for recognising the face in the uploaded photo.
 *
 * Live path rules (latency first):
 *  - At most one inference in flight. Frames offered while the previous
 *    inference is still running are dropped, never queued — queueing is
 *    what makes a swap lag seconds behind the face on slower phones, and
 *    it also protects the analyzer's bitmap pool from being overwritten
 *    while MediaPipe still reads it.
 *  - Results carry the dimensions of the frame they describe (captured at
 *    submission), not whatever frame arrived most recently.
 *  - Landmarks are copied per result; a reused buffer could be overwritten
 *    by the next result before the consumer finished reading it.
 *
 * Photo path rules (robustness first): detection is retried across
 * centre-crop, mirror, rotation, enhancement and downscale variants (see
 * [PHOTO_VARIANT_ORDER]) with lower thresholds than live mode and the
 * largest face chosen when several are present. A photo is only reported
 * as [PhotoDetectionResult.NoFace] after every variant ran; model failure
 * is reported separately so the UI never blames the user's photo for an
 * engine problem.
 */
class FaceLandmarkerHelper(
    private val context: Context,
    private val onLiveResult: (landmarks: FloatArray?, zDepths: FloatArray?, transformMatrix: FloatArray?, blendshapes: FloatArray?, imageWidth: Int, imageHeight: Int, generation: Int, inferenceMs: Float) -> Unit,
    private val onError: (message: String) -> Unit
) {
    private var liveLandmarker: FaceLandmarker? = null
    private var imageLandmarker: FaceLandmarker? = null
    private var lastTimestampMs = 0L

    /** Guards landmarker creation so warm-up and a fast first upload race safely. */
    private val createLock = Any()

    @Volatile
    private var closed = false

    /** One live inference at a time; see class doc. */
    private val liveInFlight = AtomicBoolean(false)

    @Volatile
    private var pendingFrameWidth = 0

    @Volatile
    private var pendingFrameHeight = 0

    @Volatile
    private var pendingGeneration = -1

    /**
     * Dedicated inference bitmap: written ONLY when no inference is in
     * flight, so MediaPipe never reads a frame the analyzer is overwriting.
     * The previous 4-bitmap pool rotated every camera frame regardless of
     * inference state; on slower phones inference outlived the pool and the
     * model read torn half-old/half-new frames (shaking/corrupt landmarks).
     */
    private var inferenceBitmap: Bitmap? = null
    private val inferenceCanvas = Canvas()
    private val inferencePaint = Paint(Paint.FILTER_BITMAP_FLAG)

    /** True while a live inference is running (frame should be dropped). */
    val isLiveBusy: Boolean get() = liveInFlight.get()

    /** Warm-up blank kept alive until close: detectAsync reads it async. */
    private var warmUpBitmap: Bitmap? = null

    /** Exponential moving average of live inference time, for adaptive quality. */
    @Volatile
    var inferenceEmaMs: Float = 0f
        private set

    private var inferenceCount = 0L
    private var inferenceTotalMs = 0L
    private var inferenceMaxMs = 0L
    private var droppedFrames = 0L

    /** True once the live-stream landmarker is ready. */
    val isReady: Boolean get() = liveLandmarker != null && !closed

    fun setupLive(): Boolean {
        if (closed) return false
        if (liveLandmarker != null) return true
        synchronized(createLock) {
            if (!closed && liveLandmarker == null) {
                liveLandmarker = createLandmarker(RunningMode.LIVE_STREAM)
            }
        }
        return liveLandmarker != null
    }

    /**
     * Creates BOTH landmarkers and runs one tiny throwaway inference on
     * each, so model loading and GPU shader compilation happen at app
     * start in the background — not on the first photo upload.
     * Call from a background thread. Returns true if live tracking is ready.
     */
    fun warmUp(): Boolean {
        val started = SystemClock.uptimeMillis()
        val liveOk = setupLive()
        synchronized(createLock) {
            if (!closed && imageLandmarker == null) {
                imageLandmarker = createLandmarker(RunningMode.IMAGE)
            }
        }
        try {
            val blank = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
            warmUpBitmap = blank
            imageLandmarker?.detect(BitmapImageBuilder(blank).build())
            detectLive(blank)
            // Deliberately not recycled here: the live inference is async
            // and may still be reading it. Recycled in close().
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
                if (mode == RunningMode.LIVE_STREAM) {
                    optionsBuilder
                        .setNumFaces(1)
                    // v1.4.7 pose-aware warp: facial transformation matrix
                    // magnitudes fused with landmark geometry (signs).
                    .setOutputFacialTransformationMatrixes(true)
                    // v1.4.8 blendshapes (jawOpen/mouthFunnel/mouthPucker/
                    // brows): API verified in tasks-vision 0.10.21 AAR
                    // (setOutputFaceBlendshapes + faceBlendshapes()).
                    .setOutputFaceBlendshapes(true)
                        .setMinFaceDetectionConfidence(0.45f)
                        .setMinFacePresenceConfidence(0.45f)
                        .setMinTrackingConfidence(0.45f)
                        .setResultListener { result, _ -> handleLiveResult(result) }
                        .setErrorListener { error ->
                            liveInFlight.set(false)
                            Log.e(TAG, "FaceLandmarker error", error)
                            onError(error.message ?: "Face tracking error")
                        }
                } else {
                    // Photo mode: lower thresholds and several faces (the
                    // largest is chosen). A still photo gets retries and
                    // time; missing an ordinary selfie is the failure the
                    // user actually sees, so sensitivity wins here.
                    optionsBuilder
                        .setNumFaces(4)
                        .setMinFaceDetectionConfidence(0.30f)
                        .setMinFacePresenceConfidence(0.30f)
                        .setMinTrackingConfidence(0.30f)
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
        // Capture pending metadata before releasing the in-flight gate;
        // otherwise the next submission can overwrite it before the callback.
        val resultWidth = pendingFrameWidth
        val resultHeight = pendingFrameHeight
        val resultGeneration = pendingGeneration
        liveInFlight.set(false)
        if (closed) return
        val inferenceMs = SystemClock.uptimeMillis() - result.timestampMs()
        if (inferenceMs in 0..1000) {
            inferenceEmaMs = if (inferenceEmaMs <= 0f) {
                inferenceMs.toFloat()
            } else {
                inferenceEmaMs + (inferenceMs - inferenceEmaMs) * 0.1f
            }
            inferenceCount++
            inferenceTotalMs += inferenceMs
            if (inferenceMs > inferenceMaxMs) inferenceMaxMs = inferenceMs
            if (inferenceCount % 90L == 0L) {
                Log.i(
                    TAG,
                    "Live inference avg ${inferenceTotalMs / inferenceCount}ms " +
                        "max ${inferenceMaxMs}ms over $inferenceCount frames, " +
                        "dropped $droppedFrames queued frames"
                )
            }
        }
        val faces = result.faceLandmarks()
        if (faces.isEmpty()) {
            onLiveResult(null, null, null, null, 0, 0, resultGeneration, inferenceEmaMs)
            return
        }
        val points = faces[0]
        // Fresh array per result: the consumer may still be reading the
        // previous one when the next result lands.
        val flat = FloatArray(points.size * 2)
        val zDepths = FloatArray(points.size)
        for (i in points.indices) {
            flat[i * 2] = points[i].x()
            flat[i * 2 + 1] = points[i].y()
            zDepths[i] = points[i].z()
        }
        val matrix = try {
            result.facialTransformationMatrixes().orElse(null)?.firstOrNull()
        } catch (t: Throwable) {
            null
        }
        // Blendshapes into a fresh preallocated-size array in
        // BLENDSHAPE_NAMES order (categoryName -> index).
        val blendshapes = try {
            val categories = result.faceBlendshapes().orElse(null)?.firstOrNull()
            if (categories == null) null else FloatArray(BLENDSHAPE_NAMES.size).also { out ->
                for (category in categories) {
                    val index = blendshapeIndex(category.categoryName())
                    if (index >= 0) out[index] = category.score().coerceIn(0f, 1f)
                }
            }
        } catch (t: Throwable) {
            null
        }
        onLiveResult(flat, zDepths, matrix, blendshapes, resultWidth, resultHeight, resultGeneration, inferenceEmaMs)
    }

    /**
     * Sends one upright camera frame for live tracking. Returns false when
     * the frame was dropped because an inference is already in flight
     * (the correct real-time behaviour: newest frame wins, none queue).
     * [bitmap] must not be recycled/overwritten until the result returns;
     * the analyzer's pool plus the in-flight gate guarantee that.
     */
    fun detectLive(bitmap: Bitmap, generation: Int = -1): Boolean {
        if (closed) return false
        val landmarker = liveLandmarker ?: return false
        if (!liveInFlight.compareAndSet(false, true)) {
            droppedFrames++
            return false
        }
        // Copy into the dedicated inference bitmap (gate already held, so
        // no in-flight inference can be reading it). The caller's bitmap
        // returns to its pool immediately and may be overwritten safely.
        val target = inferenceBitmap?.takeIf {
            it.width == bitmap.width && it.height == bitmap.height && !it.isRecycled
        } ?: Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888)
            .also { inferenceBitmap = it }
        inferenceCanvas.setBitmap(target)
        inferenceCanvas.drawBitmap(bitmap, 0f, 0f, inferencePaint)
        pendingFrameWidth = target.width
        pendingFrameHeight = target.height
        pendingGeneration = generation
        // MediaPipe requires strictly increasing timestamps in live-stream mode.
        var timestamp = SystemClock.uptimeMillis()
        if (timestamp <= lastTimestampMs) timestamp = lastTimestampMs + 1
        lastTimestampMs = timestamp
        return try {
            val mpImage = BitmapImageBuilder(target).build()
            landmarker.detectAsync(mpImage, timestamp)
            true
        } catch (t: Throwable) {
            liveInFlight.set(false)
            Log.w(TAG, "detectAsync failed", t)
            false
        }
    }

    /**
     * Recognises the face in an uploaded photo, retrying across variants.
     * Blocking — call from a background thread.
     */
    fun detectInPhoto(bitmap: Bitmap): PhotoDetectionResult {
        if (closed) return PhotoDetectionResult.ModelUnavailable
        if (imageLandmarker == null) {
            synchronized(createLock) {
                if (!closed && imageLandmarker == null) {
                    imageLandmarker = createLandmarker(RunningMode.IMAGE)
                }
            }
        }
        val landmarker = imageLandmarker ?: return PhotoDetectionResult.ModelUnavailable
        var anyInferenceRan = false
        for (variant in PHOTO_VARIANT_ORDER) {
            if (closed) return PhotoDetectionResult.ModelUnavailable
            var variantBitmap: Bitmap? = null
            try {
                variantBitmap = makeVariant(bitmap, variant)
                val result = landmarker.detect(BitmapImageBuilder(variantBitmap).build())
                anyInferenceRan = true
                val faces = result.faceLandmarks()
                if (faces.isNotEmpty()) {
                    // Largest face wins, not whichever the model listed first.
                    var best: FloatArray? = null
                    var bestArea = -1f
                    for (points in faces) {
                        val flat = FloatArray(points.size * 2)
                        for (i in points.indices) {
                            val mapped = photoVariantToOriginal(
                                variant, points[i].x(), points[i].y()
                            )
                            flat[i * 2] = mapped[0].coerceIn(0f, 1f)
                            flat[i * 2 + 1] = mapped[1].coerceIn(0f, 1f)
                        }
                        val area = landmarkBboxArea(flat)
                        if (area > bestArea) {
                            bestArea = area
                            best = flat
                        }
                    }
                    if (best != null) {
                        Log.i(TAG, "Photo face found via $variant")
                        return PhotoDetectionResult.Found(best, variant.name)
                    }
                }
            } catch (t: Throwable) {
                Log.w(TAG, "Photo detection variant $variant failed", t)
            } finally {
                if (variantBitmap != null && variantBitmap !== bitmap) {
                    variantBitmap.recycle()
                }
            }
        }
        return if (anyInferenceRan) PhotoDetectionResult.NoFace
        else PhotoDetectionResult.ModelUnavailable
    }

    /** Builds the bitmap for one detection variant (original returned as-is). */
    private fun makeVariant(bitmap: Bitmap, variant: PhotoVariant): Bitmap =
        when (variant) {
            PhotoVariant.ORIGINAL -> bitmap
            PhotoVariant.MIRROR_X -> transform(bitmap, Matrix().apply { postScale(-1f, 1f) })
            PhotoVariant.ROTATE_90_CW -> transform(bitmap, Matrix().apply { postRotate(90f) })
            PhotoVariant.ROTATE_270_CW -> transform(bitmap, Matrix().apply { postRotate(270f) })
            PhotoVariant.ROTATE_180 -> transform(bitmap, Matrix().apply { postRotate(180f) })
            PhotoVariant.CENTER_CROP_70 -> centerCrop(bitmap, 0.70f)
            PhotoVariant.CENTER_CROP_50 -> centerCrop(bitmap, 0.50f)
            PhotoVariant.CENTER_CROP_35 -> centerCrop(bitmap, 0.35f)
            PhotoVariant.ENHANCED -> enhanced(bitmap)
            PhotoVariant.ENHANCED_CROP_70 -> {
                val crop = centerCrop(bitmap, 0.70f)
                try {
                    enhanced(crop)
                } finally {
                    if (crop !== bitmap) crop.recycle()
                }
            }
            PhotoVariant.SMALL_512 -> {
                val scale = 512f / max(bitmap.width, bitmap.height)
                if (scale >= 1f) bitmap else Bitmap.createScaledBitmap(
                    bitmap,
                    max(1, (bitmap.width * scale).toInt()),
                    max(1, (bitmap.height * scale).toInt()),
                    true
                )
            }
        }

    private fun transform(bitmap: Bitmap, matrix: Matrix): Bitmap =
        Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)

    private fun centerCrop(bitmap: Bitmap, fraction: Float): Bitmap {
        val w = max(1, (bitmap.width * fraction).toInt())
        val h = max(1, (bitmap.height * fraction).toInt())
        val left = (bitmap.width - w) / 2
        val top = (bitmap.height - h) / 2
        val crop = Bitmap.createBitmap(bitmap, left, top, w, h)
        // Upscale small crops back toward model-friendly size.
        val longest = max(crop.width, crop.height)
        if (longest >= 640) return crop
        val scale = 640f / longest
        val scaled = Bitmap.createScaledBitmap(
            crop,
            max(1, (crop.width * scale).toInt()),
            max(1, (crop.height * scale).toInt()),
            true
        )
        if (scaled !== crop) crop.recycle()
        return scaled
    }

    /** Contrast/brightness lift for dim or flat photos. */
    private fun enhanced(bitmap: Bitmap): Bitmap {
        val out = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val contrast = 1.30f
        val brightness = 22f
        val translate = (1f - contrast) * 127.5f + brightness
        val matrix = ColorMatrix(
            floatArrayOf(
                contrast, 0f, 0f, 0f, translate,
                0f, contrast, 0f, 0f, translate,
                0f, 0f, contrast, 0f, translate,
                0f, 0f, 0f, 1f, 0f
            )
        )
        val paint = Paint().apply { colorFilter = ColorMatrixColorFilter(matrix) }
        canvas.drawBitmap(bitmap, 0f, 0f, paint)
        return out
    }

    fun close() {
        closed = true
        liveInFlight.set(false)
        synchronized(createLock) {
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
        warmUpBitmap?.recycle()
        warmUpBitmap = null
    }

    companion object {
        private const val TAG = "FaceLandmarkerHelper"
        private const val MODEL_ASSET = "face_landmarker.task"
    }
}
