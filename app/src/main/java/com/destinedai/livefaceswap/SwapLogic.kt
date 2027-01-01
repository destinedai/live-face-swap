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
    var heightFrac = 0.62f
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

/**
 * Triangle survival v2 — never remove a facial side.
 *
 * The v1 rule culled every triangle whose winding flipped relative to the
 * frame orientation. At yaw, the turning side's triangles legitimately
 * compress and some flip while still covering visible skin; culling them
 * eats that side of the face (phone proof: half-face / side removal).
 * v2 keeps a flipped triangle unless it is a *large* fold (target area a
 * substantial fraction of the area expected from the source at the current
 * face scale), and culls only true slivers: near-degenerate targets and
 * extreme-stretch triangles (the striped jaw artifacts), whose texture is
 * smeared beyond recognition.
 *
 * [expectedTargetArea] is |sourceArea| scaled by (target face width /
 * source face width)^2, so areas compare like-for-like across photo/view
 * pixel spaces. Sign of [sourceArea]/[targetArea] encodes winding.
 */
fun triangleShouldDrawV2(
    sourceArea: Float,
    targetArea: Float,
    globalFlip: Boolean,
    expectedTargetArea: Float
): Boolean {
    val expected = kotlin.math.abs(expectedTargetArea)
    if (expected < 1e-3f) return kotlin.math.abs(targetArea) >= 0.25f
    val targetAbs = kotlin.math.abs(targetArea)
    // Degenerate sliver: no visible skin, only flicker.
    if (targetAbs < expected * 0.002f) return false
    // Extreme stretch: texture smeared into stripes (jaw-edge artifacts).
    if (targetAbs > expected * 7f) return false
    val expectedSign = if (globalFlip) -sourceArea else sourceArea
    val folded = targetArea * expectedSign < 0f
    // Keep small folds (turning-side compression); cull only large folds
    // that would paint mirrored texture over visible skin.
    if (folded && targetAbs > expected * 0.35f) return false
    return true
}

/**
 * One Euro filter (Casiez et al.) for landmark stabilization: heavy
 * smoothing at rest (kills shaking/jitter), light smoothing in fast motion
 * (no lag, no swimming, head shake stays glued). [minCutoffHz] sets rest
 * smoothing, [beta] how quickly motion opens the filter, [dCutoffHz]
 * smooths the velocity estimate. Pure and unit-tested: jitter attenuation
 * at rest and step-response lag are asserted numerically.
 */
class OneEuroFilter(
    private val minCutoffHz: Float = 1.9f,
    private val beta: Float = 3.4f,
    private val dCutoffHz: Float = 1.0f
) {
    private var xHat = 0f
    private var dxHat = 0f
    private var prevRaw = 0f
    private var initialized = false

    fun reset(value: Float) {
        xHat = value
        prevRaw = value
        dxHat = 0f
        initialized = true
    }

    fun filter(raw: Float, dtMs: Long): Float {
        if (!initialized) {
            reset(raw)
            return raw
        }
        val dt = (dtMs.coerceIn(1L, 250L)) / 1000f
        val dx = (raw - prevRaw) / dt
        prevRaw = raw
        val aD = alpha(dCutoffHz, dt)
        dxHat += aD * (dx - dxHat)
        val cutoff = minCutoffHz + beta * kotlin.math.abs(dxHat)
        val a = alpha(cutoff, dt)
        xHat += a * (raw - xHat)
        return xHat
    }

    val value: Float get() = xHat
    val velocity: Float get() = dxHat

    private fun alpha(cutoffHz: Float, dtSec: Float): Float {
        val tau = 1f / (2f * Math.PI.toFloat() * cutoffHz)
        return 1f / (1f + tau / dtSec)
    }
}

/**
 * Per-landmark stabilizer: one One Euro filter per coordinate plus a
 * micro-jitter deadband. When the face is essentially still, sub-deadband
 * noise never moves the mesh (no shaking picture); real motion passes
 * through the velocity-adaptive filter immediately. Expression landmarks
 * use a higher cutoff so blink/talk stay instant.
 */
class LandmarkStabilizer(vertexCount: Int) {
    private val filtersX = Array(vertexCount) { OneEuroFilter() }
    private val filtersY = Array(vertexCount) { OneEuroFilter() }
    private val exprX = Array(vertexCount) { OneEuroFilter(minCutoffHz = 2.6f, beta = 1.4f) }
    private val exprY = Array(vertexCount) { OneEuroFilter(minCutoffHz = 2.6f, beta = 1.4f) }
    private var initialized = false
    private var lastExpression: BooleanArray? = null
    private val prevVelX = FloatArray(vertexCount)
    private val prevVelY = FloatArray(vertexCount)

    fun reset(landmarks: FloatArray, count: Int) {
        for (i in 0 until count) {
            filtersX[i].reset(landmarks[i * 2])
            filtersY[i].reset(landmarks[i * 2 + 1])
            exprX[i].reset(landmarks[i * 2])
            exprY[i].reset(landmarks[i * 2 + 1])
        }
        initialized = true
    }

    /**
     * Writes stabilized landmarks into [out]. [isExpression] marks
     * lips/eyelids/brows. Returns mean absolute movement of the output,
     * for occlusion/jitter diagnostics.
     */
    fun stabilize(
        raw: FloatArray,
        out: FloatArray,
        count: Int,
        dtMs: Long,
        isExpression: BooleanArray
    ): Float {
        lastExpression = isExpression
        if (!initialized) {
            reset(raw, count)
            System.arraycopy(raw, 0, out, 0, count * 2)
            return 0f
        }
        var movement = 0f
        for (i in 0 until count) {
            val fx = if (isExpression[i]) exprX[i] else filtersX[i]
            val fy = if (isExpression[i]) exprY[i] else filtersY[i]
            var nx = fx.filter(raw[i * 2], dtMs)
            var ny = fy.filter(raw[i * 2 + 1], dtMs)
            // Deadband: hold perfectly still under micro-jitter when the
            // landmark is not genuinely moving.
            if (kotlin.math.abs(nx - out[i * 2]) < DEADBAND &&
                kotlin.math.abs(fx.velocity) < DEADBAND_VELOCITY
            ) nx = out[i * 2]
            if (kotlin.math.abs(ny - out[i * 2 + 1]) < DEADBAND &&
                kotlin.math.abs(fy.velocity) < DEADBAND_VELOCITY
            ) ny = out[i * 2 + 1]
            movement += kotlin.math.abs(nx - out[i * 2]) + kotlin.math.abs(ny - out[i * 2 + 1])
            out[i * 2] = nx
            out[i * 2 + 1] = ny
        }
        return if (count > 0) movement / count else 0f
    }

    /**
     * Motion prediction: extrapolate stabilized landmarks to display time
     * using each filter's velocity estimate, cancelling inference+filter
     * lag that showed as a ghost double face at close range (v1.4.5 video
     * 1-3s). Displacement clamped so a velocity spike cannot throw the mesh.
     */
    fun predict(out: FloatArray, count: Int, horizonMs: Long) {
        if (!initialized || horizonMs <= 0L) return
        // v1.4.7: horizon <=30ms, clamp 0.018, velocity-decay gating.
        // v1.4.6 (60ms / 0.035) overshot on shake reversal = ghost double
        // and contributed to the floating-overlay read.
        val h = horizonMs.coerceIn(0L, 30L)
        for (i in 0 until count) {
            val vx = if (isExpressionIndex(i)) exprX[i].velocity else filtersX[i].velocity
            val vy = if (isExpressionIndex(i)) exprY[i].velocity else filtersY[i].velocity
            // Expression gain: mouth/eyes free, nose/brow identity damped.
            val gain = expressionPredictionGain(i)
            val dx = predictedDisplacement(vx, h, velocityDecayGate(prevVelX[i], vx)) * gain
            val dy = predictedDisplacement(vy, h, velocityDecayGate(prevVelY[i], vy)) * gain
            prevVelX[i] = vx
            prevVelY[i] = vy
            // Only predict genuine motion; rest stays locked (no shake).
            if (kotlin.math.abs(dx) > PREDICT_DEADBAND) out[i * 2] += dx
            if (kotlin.math.abs(dy) > PREDICT_DEADBAND) out[i * 2 + 1] += dy
        }
    }

    private fun isExpressionIndex(i: Int): Boolean = lastExpression?.getOrNull(i) ?: (i in EXPRESSION_INDICES)

    companion object {
        const val MAX_PREDICT = 0.018f
        const val PREDICT_DEADBAND = 0.0008f
        private val EXPRESSION_INDICES: Set<Int> = setOf(
            61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146,
            78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95
        )
        /** Normalised-coordinate deadband (~0.4px on a 720px-wide preview). */
        const val DEADBAND = 0.0006f
        const val DEADBAND_VELOCITY = 0.02f
    }
}

/** Per-channel colour statistics of a face region. */
data class ColourStats(
    val meanR: Float, val meanG: Float, val meanB: Float,
    val stdR: Float, val stdG: Float, val stdB: Float
)

/**
 * Reinhard-style colour transfer: map source skin statistics onto live
 * skin statistics per channel (scale = std ratio, offset = mean shift),
 * clamped so identity/contrast survive. Automatic skin-colour matching:
 * the swapped face takes the live face's tone and lighting without the
 * user touching anything. Returns [scaleR, offsetR, scaleG, offsetG,
 * scaleB, offsetB] in 0..255 space.
 */
fun colourTransfer(source: ColourStats, live: ColourStats, strength: Float = 0.55f): FloatArray {
    // Conservative bounds: v1.4.4 washed the face out (scale 0.62, offset
    // +66 crushed contrast and lifted blacks). Skin match must nudge tone,
    // never repaint it.
    fun channel(srcMean: Float, srcStd: Float, liveMean: Float, liveStd: Float): FloatArray {
        val rawScale = if (srcStd > 12f) liveStd / srcStd else 1f
        val scale = (1f + (rawScale.coerceIn(0.80f, 1.25f) - 1f) * strength)
            .coerceIn(0.82f, 1.22f)
        val offset = (liveMean - srcMean * scale) * strength
        return floatArrayOf(scale, offset.coerceIn(-38f, 38f))
    }
    val r = channel(source.meanR, source.stdR, live.meanR, live.stdR)
    val g = channel(source.meanG, source.stdG, live.meanG, live.stdG)
    val b = channel(source.meanB, source.stdB, live.meanB, live.stdB)
    return floatArrayOf(r[0], r[1], g[0], g[1], b[0], b[1])
}

/**
 * Occlusion heuristic tracker. A hand raised over the face makes landmark
 * geometry jump/shrink and jitter spike while the model tries to fit a
 * face to fingers. When that signature appears, the swap holds its last
 * good pose briefly and fades rather than painting over the hand or
 * snapping to garbage; it recovers smoothly when clean tracking returns.
 * Honest limit: this is a geometry heuristic, not hand segmentation.
 */
class OcclusionTracker {
    var occlusionAlpha: Float = 1f
        private set
    private var suspectFrames = 0
    private var cleanFrames = 0
    private var lastBboxArea = -1f
    private var baselineBboxArea = -1f
    private var lastCentroidX = -1f
    private var lastCentroidY = -1f

    /** True while the current frame looks occluded (hold last good pose). */
    fun onFrame(landmarks: FloatArray, meanJitter: Float, dtMs: Long): Boolean {
        val area = landmarkBboxArea(landmarks)
        var cx = 0f; var cy = 0f; var samples = 0
        var i = 0
        while (i < landmarks.size / 2) {
            cx += landmarks[i * 2]; cy += landmarks[i * 2 + 1]; samples++; i += 16
        }
        if (samples > 0) { cx /= samples; cy /= samples }
        val areaJump = if (lastBboxArea > 0f && area > 0f) {
            kotlin.math.abs(area - lastBboxArea) / lastBboxArea
        } else 0f
        val centroidJump = if (lastCentroidX >= 0f) {
            kotlin.math.hypot(cx - lastCentroidX, cy - lastCentroidY)
        } else 0f
        lastBboxArea = area
        lastCentroidX = cx
        lastCentroidY = cy
        // Clean head motion: centroid moves but bbox/jitter stay sane.
        // Occlusion: bbox collapses/swells AND jitter spikes together.
        val areaDeviation = if (baselineBboxArea > 0f && area > 0f) {
            kotlin.math.abs(area - baselineBboxArea) / baselineBboxArea
        } else 0f
        // Stricter than v1.4.4: genuine head motion / moving closer read as
        // jitter-vs-smoothed and locked alpha at 0.25 (ghost face). Only a
        // strong, sustained signature counts as a hand now.
        val suspect = (areaJump > 0.65f && meanJitter > 0.030f) ||
            (areaDeviation > 0.65f && meanJitter > 0.030f) ||
            (centroidJump > 0.28f && meanJitter > 0.045f)
        if (suspect) {
            suspectFrames++
            cleanFrames = 0
        } else {
            cleanFrames++
            if (cleanFrames >= 3) suspectFrames = 0
            // Baseline only learns from clean tracking.
            baselineBboxArea = if (baselineBboxArea <= 0f) area
            else baselineBboxArea + (area - baselineBboxArea) * 0.08f
        }
        // Hard re-baseline: never stay occluded longer than ~1.5s; a real
        // hand moves on, a false positive must not pin the ghost forever.
        if (suspectFrames >= 45) {
            suspectFrames = 0
            baselineBboxArea = area
        }
        val occluded = suspectFrames >= 5
        val target = if (occluded) 0.75f else 1f
        val step = smoothingAlpha(if (occluded) 0.35f else 0.30f, dtMs)
        occlusionAlpha += (target - occlusionAlpha) * step
        return occluded
    }

    fun reset() {
        occlusionAlpha = 1f
        suspectFrames = 0
        cleanFrames = 0
        lastBboxArea = -1f
        baselineBboxArea = -1f
        lastCentroidX = -1f
        lastCentroidY = -1f
    }
}

/**
 * Spring-lag sway for the hair layer: hair follows head acceleration with
 * a damped spring so it shakes alive instead of being glued static or
 * floating. State is a 2D offset + roll; [update] integrates toward the
 * head-driven target with stiffness/damping tuned for a soft lag.
 */
class HairSway(
    private val stiffness: Float = 90f,
    private val damping: Float = 11f
) {
    var offsetX = 0f
        private set
    var offsetY = 0f
        private set
    var rollDeg = 0f
        private set
    private var velX = 0f
    private var velY = 0f
    private var velRoll = 0f

    /**
     * [headVelX]/[headVelY] normalised landmark velocity per second,
     * [headRollDeg] current head roll. Hair target lags opposite the
     * motion; the spring chases it, overshooting slightly on shake.
     */
    fun update(headVelX: Float, headVelY: Float, headRollDeg: Float, dtMs: Long) {
        val dt = (dtMs.coerceIn(1L, 100L)) / 1000f
        val targetX = (-headVelX * 0.045f).coerceIn(-0.06f, 0.06f)
        val targetY = (-headVelY * 0.035f).coerceIn(-0.05f, 0.05f)
        val targetRoll = (headRollDeg * 0.82f).coerceIn(-28f, 28f)
        velX += ((targetX - offsetX) * stiffness - velX * damping) * dt
        velY += ((targetY - offsetY) * stiffness - velY * damping) * dt
        velRoll += ((targetRoll - rollDeg) * stiffness - velRoll * damping) * dt
        offsetX += velX * dt
        offsetY += velY * dt
        rollDeg += velRoll * dt
    }

    fun reset() {
        offsetX = 0f; offsetY = 0f; rollDeg = 0f
        velX = 0f; velY = 0f; velRoll = 0f
    }
}

/**
 * Feather alpha v3 (v1.4.6). The v1.4.5 elliptical feather made diagonal
 * cheek/jaw/forehead vertices transparent (ellipse ratio >0.93 inside the
 * real oval polygon) and oval vertices alpha 0 shrank opaque coverage —
 * the cheek seam / patch / "half face" in his video. Now every mesh vertex
 * including the oval is opaque; feathering happens in a synthetic border
 * ring OUTSIDE the oval (ratio >1), so coverage is full and the join blends
 * over hair/background instead of cutting into the face.
 */
fun featherAlpha(ratio: Float, isOval: Boolean, yawAmount: Float): Float {
    if (ratio <= 1f) return 1f
    val border = borderExpansion(yawAmount)
    if (ratio >= border) return 0f
    val t = (border - ratio) / (border - 1f)
    return Math.pow(t.toDouble(), 0.8).toFloat().coerceIn(0f, 1f)
}

/** Border-ring expansion beyond the oval: wider frontal, tighter profile. */
fun borderExpansion(yawAmount: Float): Float =
    1.10f - yawAmount.coerceIn(0f, 1f) * 0.04f

/**
 * Coverage displacement: outer vertices pushed outward with a smooth
 * falloff (interior features untouched, so eyes/nose/mouth never offset),
 * expanding opaque coverage past the oval onto cheek/jaw/forehead edge.
 */
fun coverageDisplacement(ratio: Float, yawAmount: Float): Float {
    val t = ((ratio - 0.55f) / 0.45f).coerceIn(0f, 1f)
    val smooth = t * t * (3f - 2f * t)
    val amount = 0.028f - yawAmount.coerceIn(0f, 1f) * 0.014f
    return 1f + amount * smooth
}

/** Combined swap alpha. Frontal still face must be exactly 1.0 (tested). */
fun combinedSwapAlpha(
    feather: Float, pose: Float, presence: Float, occlusion: Float
): Float = (feather * pose * presence * occlusion).coerceIn(0f, 1f)

/** Pose alpha: never remove/fade a side (user requirement). */
fun poseAlphaForYaw(yawAmount: Float): Float =
    if (yawAmount <= 0.85f) 1f else 1f - (yawAmount - 0.85f) / 0.15f * 0.08f

/**
 * Mouth interior culling only for a genuinely wide-open mouth (real teeth
 * show). v1.4.5 threshold 0.16 culled at talking/closed mouths, leaving a
 * grey hole. Below this, source mouth texture fills the interior.
 */
const val MOUTH_CULL_OPENNESS = 0.34f
fun mouthInteriorShouldCull(openness: Float): Boolean = openness > MOUTH_CULL_OPENNESS

/**
 * GL texture coordinates for the recorder camera quad (BL, BR, TL, TR).
 * GLUtils uploads the bitmap top row at v=0, so v is the row fraction
 * from the top: bottom vertices sample cropBottom, top sample cropTop.
 * v1.4.4 inverted this (1-cropBottom / 1-cropTop) — upside-down MP4.
 */
fun glQuadTexCoords(crop: FloatArray): FloatArray {
    val left = crop[0]; val top = crop[1]
    val right = crop[0] + crop[2]; val bottom = crop[1] + crop[3]
    return floatArrayOf(left, bottom, right, bottom, left, top, right, top)
}

/** GL mesh texture coordinate: identical to preview normalised UV. */
fun glMeshTexCoord(x: Float, y: Float): FloatArray = floatArrayOf(x, y)

/** Statistics of a candidate hair matte, for the quality gate. */
data class HairMatteStats(
    val cornerDistance: Float,
    val separability: Float,
    val keptFraction: Float,
    val borderAlpha: Float,
    val eyeBandAlpha: Float,
    val anchorClamped: Boolean,
    val sourceFaceWidthFrac: Float
)

/**
 * Hair layer quality gate: OFF unless provably good. A missing hair layer
 * (own hair shows) always beats a black/textured rectangle (v1.4.4 phone
 * proof). Dark background + dark hair cannot be separated by colour
 * distance, so it gates OFF honestly instead of guessing.
 */
fun hairMatteAccepted(stats: HairMatteStats): Boolean {
    if (stats.anchorClamped) return false
    if (stats.sourceFaceWidthFrac < 0.18f || stats.sourceFaceWidthFrac > 0.70f) return false
    if (stats.cornerDistance > 18f) return false
    if (stats.separability < 70f) return false
    if (stats.keptFraction < 0.06f || stats.keptFraction > 0.45f) return false
    if (stats.borderAlpha > 0.08f) return false
    if (stats.eyeBandAlpha > 0.02f) return false
    return true
}
