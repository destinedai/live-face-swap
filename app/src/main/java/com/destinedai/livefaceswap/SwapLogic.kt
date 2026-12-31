package com.destinedai.livefaceswap

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Pure, JVM-testable decision logic shared by the face-swap, photo-detection
 * and recording paths. Kept free of Android types on purpose: every function
 * here has a regression test, because each one encodes a bug that shipped.
 */

/** Signed area (x2) of a triangle; sign encodes winding/orientation. */
fun signedTriangleArea(
    ax: Float, ay: Float, bx: Float, by: Float, cx: Float, cy: Float
): Float = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

/**
 * Whether a warped triangle should be drawn.
 *
 * The front-camera analysis frame is mirrored so landmarks match the selfie
 * preview, while the uploaded photo is not mirrored. Mirroring flips the
 * winding of *every* triangle, so comparing target winding directly against
 * source winding culls the entire mesh on the front camera (the swap simply
 * never appears) while the back camera works. [globalFlip] is the frame-level
 * orientation (derived from the whole mesh, see [meshOrientationFlipped]);
 * only triangles whose winding differs from the *expected* orientation for
 * this frame are folded over and culled. Degenerate (near-zero area)
 * triangles are always culled: they smear texture into slivers.
 */
fun triangleShouldDraw(sourceArea: Float, targetArea: Float, globalFlip: Boolean): Boolean {
    // Areas are in square pixels on both sides. Near-degenerate triangles
    // flip sign on landmark noise and flicker/smear; cull them outright.
    if (kotlin.math.abs(sourceArea) < 0.25f || kotlin.math.abs(targetArea) < 0.25f) return false
    val expectedSign = if (globalFlip) -sourceArea else sourceArea
    return targetArea * expectedSign > 0f
}

/**
 * True when the target mesh as a whole is mirrored relative to the source
 * mesh (front camera). Compares the summed signed area of all triangles;
 * individual folded triangles cannot sway the total.
 */
fun meshOrientationFlipped(sourceAreas: FloatArray, targetAreas: FloatArray): Boolean {
    var sourceTotal = 0f
    var targetTotal = 0f
    val n = min(sourceAreas.size, targetAreas.size)
    for (i in 0 until n) {
        sourceTotal += sourceAreas[i]
        targetTotal += targetAreas[i]
    }
    if (sourceTotal == 0f || targetTotal == 0f) return false
    return sourceTotal * targetTotal < 0f
}

/**
 * Frame-rate-independent smoothing factor. [alphaAt30Fps] is the fraction of
 * the new position taken per frame at 30 fps; the returned factor gives the
 * same time constant at any frame rate, so lag/jitter do not change when the
 * device drops to 15 fps or runs at 60 fps.
 */
fun smoothingAlpha(alphaAt30Fps: Float, dtMs: Long): Float {
    val a = alphaAt30Fps.coerceIn(0.01f, 0.99f)
    if (dtMs <= 0L) return a
    val frames = dtMs / (1000f / 30f)
    return (1f - exp(frames * kotlin.math.ln(1f - a))).coerceIn(0.01f, 0.98f)
}

/** Variants of an uploaded photo tried when face detection fails. */
enum class PhotoVariant {
    ORIGINAL,
    CENTER_CROP_70,
    CENTER_CROP_50,
    CENTER_CROP_35,
    MIRROR_X,
    ROTATE_90_CW,
    ROTATE_270_CW,
    ROTATE_180,
    ENHANCED,
    ENHANCED_CROP_70,
    SMALL_512
}

/**
 * Maps a normalised point detected in a [variant] image back to normalised
 * coordinates in the original photo. Returns floatArrayOf(x, y).
 */
fun photoVariantToOriginal(variant: PhotoVariant, x: Float, y: Float): FloatArray =
    when (variant) {
        PhotoVariant.ORIGINAL, PhotoVariant.ENHANCED, PhotoVariant.SMALL_512 ->
            floatArrayOf(x, y)
        PhotoVariant.MIRROR_X -> floatArrayOf(1f - x, y)
        // Variant was rotated 90° clockwise: (x,y) -> (1-y, x); invert it.
        PhotoVariant.ROTATE_90_CW -> floatArrayOf(y, 1f - x)
        // Variant was rotated 270° clockwise: (x,y) -> (y, 1-x); invert it.
        PhotoVariant.ROTATE_270_CW -> floatArrayOf(1f - y, x)
        PhotoVariant.ROTATE_180 -> floatArrayOf(1f - x, 1f - y)
        PhotoVariant.CENTER_CROP_70 -> cropToOriginal(0.70f, x, y)
        PhotoVariant.CENTER_CROP_50 -> cropToOriginal(0.50f, x, y)
        PhotoVariant.CENTER_CROP_35 -> cropToOriginal(0.35f, x, y)
        PhotoVariant.ENHANCED_CROP_70 -> cropToOriginal(0.70f, x, y)
    }

private fun cropToOriginal(fraction: Float, x: Float, y: Float): FloatArray {
    val inset = (1f - fraction) / 2f
    return floatArrayOf(inset + x * fraction, inset + y * fraction)
}

/** Order in which photo variants are attempted: cheapest/most likely first. */
val PHOTO_VARIANT_ORDER: List<PhotoVariant> = listOf(
    PhotoVariant.ORIGINAL,
    PhotoVariant.CENTER_CROP_70,
    PhotoVariant.CENTER_CROP_50,
    PhotoVariant.MIRROR_X,
    PhotoVariant.ROTATE_90_CW,
    PhotoVariant.ROTATE_270_CW,
    PhotoVariant.ENHANCED,
    PhotoVariant.ENHANCED_CROP_70,
    PhotoVariant.CENTER_CROP_35,
    PhotoVariant.SMALL_512,
    PhotoVariant.ROTATE_180
)

/**
 * Fallback source alignment when detection fails on every variant: map a
 * template face (the live camera landmarks, normalised) into a centred
 * face-region rectangle of the uploaded photo, producing texture coordinates
 * for every mesh vertex. The swap still happens — alignment is approximate
 * because it assumes the face is roughly centred in the photo — instead of
 * dead-ending with "no face found".
 *
 * [template] is a flat normalised landmark array; [rectLeft]/[rectTop]/
 * [rectWidth]/[rectHeight] are normalised photo coordinates of the assumed
 * face region. Returns flat normalised texture coordinates.
 */
fun fallbackTextureCoords(
    template: FloatArray,
    rectLeft: Float,
    rectTop: Float,
    rectWidth: Float,
    rectHeight: Float
): FloatArray {
    val count = template.size / 2
    if (count == 0) return FloatArray(0)
    var minX = Float.MAX_VALUE
    var minY = Float.MAX_VALUE
    var maxX = -Float.MAX_VALUE
    var maxY = -Float.MAX_VALUE
    for (i in 0 until count) {
        minX = min(minX, template[i * 2])
        maxX = max(maxX, template[i * 2])
        minY = min(minY, template[i * 2 + 1])
        maxY = max(maxY, template[i * 2 + 1])
    }
    val spanX = max(maxX - minX, 1e-4f)
    val spanY = max(maxY - minY, 1e-4f)
    val out = FloatArray(count * 2)
    for (i in 0 until count) {
        out[i * 2] = rectLeft + (template[i * 2] - minX) / spanX * rectWidth
        out[i * 2 + 1] = rectTop + (template[i * 2 + 1] - minY) / spanY * rectHeight
    }
    return out
}

/**
 * Centred face-region rectangle (normalised) assumed by the fallback for a
 * photo of [photoWidth]x[photoHeight]: a portrait face box in the middle of
 * the frame, sized from the shorter edge so it stays inside the photo.
 */
fun fallbackFaceRect(photoWidth: Int, photoHeight: Int): FloatArray {
    if (photoWidth <= 0 || photoHeight <= 0) return floatArrayOf(0.15f, 0.08f, 0.70f, 0.84f)
    val aspect = photoWidth.toFloat() / photoHeight.toFloat()
    // Face box aspect (w/h) ~0.78. Height 84% of frame, width derived, both
    // clamped so the box never leaves the photo.
    var heightFrac = 0.84f
    var widthFrac = heightFrac * 0.78f / aspect
    if (widthFrac > 0.92f) {
        widthFrac = 0.92f
        heightFrac = widthFrac * aspect / 0.78f
    }
    val left = (1f - widthFrac) / 2f
    val top = (1f - heightFrac) / 2f
    return floatArrayOf(left, top, widthFrac, heightFrac)
}

/**
 * Presentation timestamp (µs) for an audio chunk in a recording, derived
 * from the sample clock rather than wall-clock arrival (arrival jitter and
 * a stale monotonic guard from a previous recording both desync A/V).
 * [samplesBefore] is the engine's total produced samples before this chunk,
 * [firstSamplesBefore] the same value for the first chunk of this recording.
 */
fun audioChunkPtsUs(
    samplesBefore: Long,
    firstSamplesBefore: Long,
    sampleRate: Int,
    latencyCompensationUs: Long,
    lastPtsUs: Long,
    chunkSamples: Int
): Long {
    val relative = max(0L, samplesBefore - firstSamplesBefore)
    var pts = relative * 1_000_000L / max(1, sampleRate) - latencyCompensationUs
    if (pts < 0L) pts = 0L
    if (lastPtsUs >= 0L && pts <= lastPtsUs) {
        // Never go backwards; advance by at least this chunk's duration
        // fraction so timestamps stay honest instead of +1ms steps.
        val step = max(1_000L, chunkSamples * 1_000_000L / max(1, sampleRate) / 2L)
        pts = lastPtsUs + step
    }
    return pts
}

/** Centre-crop rectangle (left, top, width, height; normalised) that makes
 * a frame of [frameAspect] fill [targetAspect] without distortion. Used so
 * recorded video framing matches the FILL_CENTER preview the user framed. */
fun centerCropRect(frameAspect: Float, targetAspect: Float): FloatArray {
    if (frameAspect <= 0f || targetAspect <= 0f) return floatArrayOf(0f, 0f, 1f, 1f)
    return if (targetAspect < frameAspect) {
        val visibleWidth = targetAspect / frameAspect
        floatArrayOf((1f - visibleWidth) / 2f, 0f, visibleWidth, 1f)
    } else {
        val visibleHeight = frameAspect / targetAspect
        floatArrayOf(0f, (1f - visibleHeight) / 2f, 1f, visibleHeight)
    }
}

/** Mouth openness: inner-lip height / mouth width, aspect-corrected. */
fun mouthOpenness(landmarks: FloatArray, imageWidth: Int, imageHeight: Int): Float {
    if (landmarks.size < 292 * 2 || imageWidth <= 0 || imageHeight <= 0) return 0f
    val lipHeight = kotlin.math.abs(landmarks[14 * 2 + 1] - landmarks[13 * 2 + 1]) * imageHeight
    val mouthWidth = kotlin.math.abs(landmarks[291 * 2] - landmarks[61 * 2]) * imageWidth
    return if (mouthWidth <= 1f) 0f else lipHeight / mouthWidth
}

/** Area of the bounding box of flat normalised landmarks (largest-face pick). */
fun landmarkBboxArea(landmarks: FloatArray): Float {
    val count = landmarks.size / 2
    if (count == 0) return 0f
    var minX = Float.MAX_VALUE
    var minY = Float.MAX_VALUE
    var maxX = -Float.MAX_VALUE
    var maxY = -Float.MAX_VALUE
    for (i in 0 until count) {
        minX = min(minX, landmarks[i * 2])
        maxX = max(maxX, landmarks[i * 2])
        minY = min(minY, landmarks[i * 2 + 1])
        maxY = max(maxY, landmarks[i * 2 + 1])
    }
    return max(0f, maxX - minX) * max(0f, maxY - minY)
}
