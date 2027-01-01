package com.destinedai.livefaceswap

/**
 * Pure photo-input safety logic (v1.5.0 crash fix).
 *
 * Rule: picking a photo must NEVER close the app. Every stage
 * (decode, detection, colour stats, hair ML/heuristic, thumbnail)
 * is guarded; a failed stage falls back (smaller bitmap, heuristic
 * hair, approximate alignment, unreadable status) instead of
 * propagating an exception to the UI thread or an executor thread,
 * whose uncaught exceptions kill the process.
 */

/** Largest decoded photo dimension (face texture quality cap). */
const val MAX_PHOTO_DIMENSION_PX = 1600

/** Decoded pixel budget: 1600x1600 ARGB = ~10MB worst case. */
const val MAX_PHOTO_PIXELS = 1600L * 1600L

/** Reject absurd source dimensions before allocating anything. */
const val MAX_SOURCE_DIMENSION_PX = 32768

data class PhotoDecodePlan(
    val sampleSize: Int,
    val expectedWidth: Int,
    val expectedHeight: Int
)

/**
 * Bounds-first decode plan, or null when the bounds are unreadable
 * or absurd (corrupt file, zero/negative dims, gigapixel header).
 * Sample size is a power of two bringing the longest side to at
 * most [maxDimension] and total pixels within [maxPixels].
 */
fun photoDecodePlan(
    boundsWidth: Int,
    boundsHeight: Int,
    maxDimension: Int = MAX_PHOTO_DIMENSION_PX,
    maxPixels: Long = MAX_PHOTO_PIXELS
): PhotoDecodePlan? {
    if (boundsWidth <= 0 || boundsHeight <= 0) return null
    if (boundsWidth > MAX_SOURCE_DIMENSION_PX ||
        boundsHeight > MAX_SOURCE_DIMENSION_PX
    ) return null
    if (maxDimension <= 0 || maxPixels <= 0) return null
    var sample = 1
    while (true) {
        val w = maxOf(1, boundsWidth / sample)
        val h = maxOf(1, boundsHeight / sample)
        if (maxOf(w, h) <= maxDimension && w.toLong() * h.toLong() <= maxPixels) {
            return PhotoDecodePlan(sample, w, h)
        }
        if (sample >= 1024) return PhotoDecodePlan(sample, w, h)
        sample *= 2
    }
}

/**
 * Session gate for the ML hair segmenter: one failure (init,
 * inference, bad mask) disables ML for the rest of the session and
 * the heuristic matte takes over. A native/GPU crash cannot be
 * caught, so the segmenter additionally runs CPU-only, off the
 * main thread, on a downscaled bitmap (see HairSegmenter).
 */
class SegmenterGate {
    @Volatile
    var disabledForSession: Boolean = false
        private set

    fun mayRun(onMainThread: Boolean, bitmapWidth: Int, bitmapHeight: Int): Boolean {
        if (disabledForSession) return false
        if (onMainThread) return false
        if (bitmapWidth <= 0 || bitmapHeight <= 0) return false
        return true
    }

    fun recordFailure() {
        disabledForSession = true
    }

    /** Test/restart hook. */
    fun reset() {
        disabledForSession = false
    }
}

/** Downscale factor so the segmenter input longest side <= [maxSide]. */
fun segmenterInputScale(width: Int, height: Int, maxSide: Int = 512): Float {
    if (width <= 0 || height <= 0 || maxSide <= 0) return 1f
    val longest = maxOf(width, height)
    return if (longest <= maxSide) 1f else maxSide.toFloat() / longest
}

/** Mask dimensions from the segmenter are sane and bounded. */
fun hairMaskSane(width: Int, height: Int, confidenceCount: Int): Boolean {
    if (width <= 0 || height <= 0) return false
    if (width > 1024 || height > 1024) return false
    return confidenceCount >= width * height
}

/**
 * Runs [stage], returning its result or [fallback] on ANY throwable
 * (including OutOfMemoryError from a huge photo). This is the
 * never-crash contract for every photo-input stage.
 */
inline fun <T> safePhotoStage(fallback: T, stage: () -> T): T =
    try {
        stage()
    } catch (t: Throwable) {
        fallback
    }
