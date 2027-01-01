package com.destinedai.livefaceswap

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * v1.4.9 — remaining Gemini gaps, pure logic (JVM-testable).
 * Angle persistence, hand composite, colour-transfer lock, hairline
 * soft matte, mouth dynamics, skin high-pass, rim/specular, eyes,
 * neck rotation, motion blur, thermal PTS guardrails.
 * Honest scope: deterministic math + integration hooks; true depth
 * segmentation / neural identity remain deferred (see README).
 */

// ---------------------------------------------------- 1. angle hold --

/**
 * Temporal track hold: when detection drops at an extreme angle the
 * swap must NOT vanish. Alpha stays 1 through the hold window
 * (250ms, inside Gemini 150-300ms), then decays over 150ms
 * (~5 frames at 30fps) only if tracking stays lost. Reacquisition
 * restores 1 immediately. Confidence scales feather width, never
 * hard-cuts alpha.
 */
class TrackHoldTracker(
    private val holdMs: Long = 250L,
    private val decayMs: Long = 150L
) {
    private var lastSeenMs: Long = -1L
    private var extremePose: Boolean = false
    var alpha: Float = 0f
        private set
    val holding: Boolean get() = lastSeenMs >= 0L && alpha > 0f

    fun onSeen(nowMs: Long, yawDeg: Float, pitchDeg: Float): Float {
        lastSeenMs = nowMs
        extremePose = abs(yawDeg) > 45f || abs(pitchDeg) > 35f
        alpha = 1f
        return alpha
    }

    /** Alpha at [nowMs] with no new detection. */
    fun advance(nowMs: Long): Float {
        if (lastSeenMs < 0L) { alpha = 0f; return alpha }
        val lostFor = nowMs - lastSeenMs
        // Extreme pose gets the full hold; frontal loss (face left
        // frame) holds briefly too so detector blinks never pop.
        val hold = if (extremePose) holdMs else holdMs * 2 / 5
        alpha = when {
            lostFor <= hold -> 1f
            lostFor >= hold + decayMs -> 0f
            else -> 1f - (lostFor - hold).toFloat() / decayMs.toFloat()
        }
        return alpha
    }

    fun reset() { lastSeenMs = -1L; alpha = 0f; extremePose = false }
}

/** Confidence-gated feather: low confidence widens feather, alpha kept. */
fun confidenceFeatherScale(confidence: Float): Float =
    1f + (1f - confidence.coerceIn(0f, 1f)) * 0.6f

/** Pose alpha v1.4.9: floor 0.92 even at full profile — never gone. */
fun poseAlphaPersistent(yawAmount: Float, pitchAmount: Float): Float {
    val t = max(yawAmount, pitchAmount).coerceIn(0f, 1f)
    return if (t <= 0.85f) 1f else 1f - (t - 0.85f) / 0.15f * 0.08f
}

// ------------------------------------------------- 2. hand composite --

/**
 * Temporal smoothing for the occlusion discrepancy grid: 2-3 frame
 * EMA so finger edges do not flicker. Alpha drops fast (hand
 * arriving must win immediately) and recovers slower.
 */
class OcclusionGridSmoother(private val size: Int) {
    private val current = FloatArray(size) { 1f }
    private var initialized = false

    fun reset() { current.fill(1f); initialized = false }

    fun update(raw: FloatArray, out: FloatArray) {
        if (!initialized) {
            for (i in 0 until min(size, raw.size)) current[i] = raw[i]
            initialized = true
        } else {
            for (i in 0 until min(size, raw.size)) {
                val target = raw[i].coerceIn(0f, 1f)
                // Fast attack toward occlusion, slower release.
                val a = if (target < current[i]) 0.75f else 0.35f
                current[i] += (target - current[i]) * a
            }
        }
        for (i in 0 until min(size, out.size)) out[i] = current[i]
    }
}

/**
 * Hand contact shadow: where discrepancy alpha is mid-range (hand
 * edge), a soft shadow sells depth. Returns shadow alpha 0..0.22,
 * peaking at the contact boundary, zero on skin and deep hand.
 */
fun handContactShadowAlpha(discrepancyAlpha: Float): Float {
    val a = discrepancyAlpha.coerceIn(0f, 1f)
    if (a >= 0.98f || a <= 0.36f) return 0f
    val t = (a - 0.36f) / 0.62f
    return (4f * t * (1f - t) * 0.22f).coerceIn(0f, 0.22f)
}

/** Dilate radius px for hand mask at a given face width (4-8px). */
fun handDilatePx(faceWidthPx: Float): Float =
    (faceWidthPx * 0.02f).coerceIn(4f, 8f)

// ------------------------------------------- 3. colour transfer lock --

/** sRGB 0..1 -> linear light. */
fun srgbToLinear(c: Float): Float {
    val s = c.coerceIn(0f, 1f)
    return if (s <= 0.04045f) s / 12.92f
    else ((s + 0.055f) / 1.055f).toDouble().pow(2.4).toFloat()
}

/** Linear light -> sRGB 0..1. */
fun linearToSrgb(c: Float): Float {
    val v = c.coerceIn(0f, 1f)
    return if (v <= 0.0031308f) 12.92f * v
    else 1.055f * v.toDouble().pow(1.0 / 2.4).toFloat() - 0.055f
}

/** BT.709 OETF (linear -> signal) and inverse, for recording lock. */
fun bt709Encode(linear: Float): Float {
    val v = linear.coerceIn(0f, 1f)
    return if (v < 0.018f) 4.5f * v
    else 1.099f * v.toDouble().pow(0.45).toFloat() - 0.099f
}

fun bt709Decode(signal: Float): Float {
    val s = signal.coerceIn(0f, 1f)
    return if (s < 0.081f) s / 4.5f
    else ((s + 0.099f) / 1.099f).toDouble().pow(1.0 / 0.45).toFloat()
}

/**
 * CIEDE2000 colour difference between two Lab colours. Harness
 * target: seam DeltaE < 2.0 after transfer (was 3.83 proxy).
 */
fun deltaE2000(lab1: FloatArray, lab2: FloatArray): Float {
    val l1 = lab1[0].toDouble(); val a1 = lab1[1].toDouble(); val b1 = lab1[2].toDouble()
    val l2 = lab2[0].toDouble(); val a2 = lab2[1].toDouble(); val b2 = lab2[2].toDouble()
    val c1 = sqrt(a1 * a1 + b1 * b1); val c2 = sqrt(a2 * a2 + b2 * b2)
    val cBar = (c1 + c2) / 2.0
    val cBar7 = cBar.pow(7.0)
    val g = 0.5 * (1.0 - sqrt(cBar7 / (cBar7 + 25.0.pow(7.0))))
    val ap1 = a1 * (1.0 + g); val ap2 = a2 * (1.0 + g)
    val cp1 = sqrt(ap1 * ap1 + b1 * b1); val cp2 = sqrt(ap2 * ap2 + b2 * b2)
    fun hp(ap: Double, b: Double): Double {
        if (ap == 0.0 && b == 0.0) return 0.0
        var h = Math.toDegrees(atan2(b, ap))
        if (h < 0) h += 360.0
        return h
    }
    val hp1 = hp(ap1, b1); val hp2 = hp(ap2, b2)
    val dLp = l2 - l1; val dCp = cp2 - cp1
    var dhp = when {
        cp1 * cp2 == 0.0 -> 0.0
        abs(hp2 - hp1) <= 180.0 -> hp2 - hp1
        hp2 - hp1 > 180.0 -> hp2 - hp1 - 360.0
        else -> hp2 - hp1 + 360.0
    }
    val dHp = 2.0 * sqrt(cp1 * cp2) * sin(Math.toRadians(dhp / 2.0))
    val lBar = (l1 + l2) / 2.0; val cpBar = (cp1 + cp2) / 2.0
    var hpBar = when {
        cp1 * cp2 == 0.0 -> hp1 + hp2
        abs(hp1 - hp2) <= 180.0 -> (hp1 + hp2) / 2.0
        hp1 + hp2 < 360.0 -> (hp1 + hp2 + 360.0) / 2.0
        else -> (hp1 + hp2 - 360.0) / 2.0
    }
    val t = 1.0 - 0.17 * cos(Math.toRadians(hpBar - 30.0)) +
        0.24 * cos(Math.toRadians(2.0 * hpBar)) +
        0.32 * cos(Math.toRadians(3.0 * hpBar + 6.0)) -
        0.20 * cos(Math.toRadians(4.0 * hpBar - 63.0))
    val dTheta = 30.0 * exp(-((hpBar - 275.0) / 25.0).pow(2.0))
    val cpBar7 = cpBar.pow(7.0)
    val rc = 2.0 * sqrt(cpBar7 / (cpBar7 + 25.0.pow(7.0)))
    val sl = 1.0 + 0.015 * (lBar - 50.0).pow(2.0) / sqrt(20.0 + (lBar - 50.0).pow(2.0))
    val sc = 1.0 + 0.045 * cpBar
    val sh = 1.0 + 0.015 * cpBar * t
    val rt = -sin(Math.toRadians(2.0 * dTheta)) * rc
    val termL = dLp / sl; val termC = dCp / sc; val termH = dHp / sh
    return sqrt(termL * termL + termC * termC + termH * termH + rt * termC * termH).toFloat()
}

/**
 * Stronger Lab transfer (v1.4.9): kL 0.45, ka/kb 0.80 toward live
 * skin — seam DeltaE target <2 while identity shading survives
 * (std ratio still clamped). Same affine out format as v1.4.8.
 */
fun reinhardLabTransferV149(source: ColourStats, live: ColourStats, out: FloatArray) {
    val srcLab = FloatArray(3); val liveLab = FloatArray(3); val tgt = FloatArray(3)
    srgbToLab(source.meanR, source.meanG, source.meanB, srcLab)
    srgbToLab(live.meanR, live.meanG, live.meanB, liveLab)
    labToSrgb(
        srcLab[0] + (liveLab[0] - srcLab[0]) * 0.45f,
        srcLab[1] + (liveLab[1] - srcLab[1]) * 0.80f,
        srcLab[2] + (liveLab[2] - srcLab[2]) * 0.80f,
        tgt
    )
    fun channel(index: Int, srcMean: Float, srcStd: Float, liveStd: Float, targetMean: Float) {
        val rawScale = if (srcStd > 8f) liveStd / srcStd else 1f
        val scale = (1f + (rawScale.coerceIn(0.65f, 1.45f) - 1f) * 0.55f)
            .coerceIn(0.82f, 1.22f)
        out[index] = scale
        out[index + 1] = (targetMean - srcMean * scale).coerceIn(-44f, 44f)
    }
    channel(0, source.meanR, source.stdR, live.stdR, tgt[0])
    channel(2, source.meanG, source.stdG, live.stdG, tgt[1])
    channel(4, source.meanB, source.stdB, live.stdB, tgt[2])
}

// ------------------------------------------------------ 4. hairline --

/** Soft hair matte alpha: confidence smoothstep, never binary. */
fun hairSoftAlpha(confidence: Float): Float =
    smoothstep01((confidence.coerceIn(0f, 1f) - 0.30f) / 0.40f) * 0.85f

/** Temporal EMA for hair alpha (0.35-0.50 band, anti-chatter). */
class HairAlphaEma(private val alpha: Float = 0.42f) {
    private var current: Float = -1f
    fun reset() { current = -1f }
    fun update(target: Float): Float {
        val t = target.coerceIn(0f, 1f)
        current = if (current < 0f) t else current + (t - current) * alpha
        return current
    }
}

/** Hairline AO modulated by edge contrast: dark hair, less AO. */
fun hairlineAoAlphaModulated(edgeContrast: Float): Float =
    (0.08f + edgeContrast.coerceIn(0f, 1f) * 0.10f).coerceIn(0.08f, 0.18f)

// ------------------------------------------------- 5. mouth dynamics --

/** Inner-lip feather px, resolution scaled (1.5-3px @1080p). */
fun mouthFeatherPx(faceWidthPx: Float): Float =
    (faceWidthPx * 0.006f).coerceIn(1.5f, 3f)

/** Cavity luminance match gain toward live mouth interior. */
fun cavityLuminanceGain(sourceLum: Float, liveLum: Float): Float {
    if (sourceLum <= 4f) return 1f
    return (liveLum / sourceLum).coerceIn(0.75f, 1.30f)
}

/** Lip-corner pull for phonemes: smile widens, funnel/pucker narrow. */
fun lipCornerScale(smile: Float, funnel: Float, pucker: Float): Float =
    (1f + smile.coerceIn(0f, 1f) * 0.06f -
        max(funnel, pucker).coerceIn(0f, 1f) * 0.08f).coerceIn(0.90f, 1.08f)

// ---------------------------------------------- 6. skin high-pass ----

/** DoG high-pass reinject weight, interior only (0.15-0.35). */
fun highPassWeight(ratioFromCentre: Float, noiseStd: Float): Float {
    if (ratioFromCentre > 0.92f) return 0f // never across edges
    val base = 0.28f - (noiseStd.coerceIn(0f, 12f) / 12f) * 0.13f
    val edgeFade = smoothstep01((0.92f - ratioFromCentre) / 0.25f)
    return (base * edgeFade).coerceIn(0f, 0.35f)
}

/** Difference-of-Gaussians kernel centre weight for sigma 1.5-3px. */
fun dogCentreWeight(sigmaPx: Float): Float =
    (1f - 1f / (1f + sigmaPx.coerceIn(1.5f, 3f))).coerceIn(0.5f, 0.8f)

// ------------------------------------------------ 7. rim / specular --

/** Rim shade: edge vertices catch side light, capped. */
fun rimShade(relX: Float, relY: Float, gradient: Float): Float {
    val edge = smoothstep01((abs(relX) - 0.55f) / 0.45f)
    val side = if (relX * gradient > 0f) 1f else -0.6f
    return (1f + edge * side * abs(gradient).coerceIn(0f, 0.35f) * 0.35f)
        .coerceIn(0.88f, 1.12f)
}

/** Specular cap for lips/nose: highlights roll off, never clip flat. */
fun specularCap(luminance: Float, cap: Float = 242f): Float {
    if (luminance <= cap) return luminance
    val over = luminance - cap
    return cap + over * 0.25f
}

/** Shadow-direction shade offset sign from light gradient. */
fun shadowShade(relX: Float, gradient: Float): Float =
    (1f - relX.coerceIn(-1f, 1f) * gradient.coerceIn(-0.35f, 0.35f) * 0.22f)
        .coerceIn(0.90f, 1.10f)

// --------------------------------------------------------- 8. eyes ---

val EYE_INTERIOR_LANDMARKS: Set<Int> = setOf(
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
    468, 469, 470, 471, 472, 473, 474, 475, 476, 477
)

/**
 * Eye interior alpha: live catchlights/iris must not be fully
 * overwritten by source texture. Open eye keeps 25% live show-
 * through at the interior; closed eye (blink) full swap lid.
 */
fun eyeInteriorAlpha(blink: Float): Float =
    (0.75f + blink.coerceIn(0f, 1f) * 0.25f).coerceIn(0.75f, 1f)

/** Blink timing alpha: closure 80-130ms, reopen 120-180ms. */
fun blinkTimingAlpha(closing: Boolean, dtMs: Long): Float {
    val tauMs = if (closing) 45f else 70f
    return (1f - exp(-dtMs.coerceIn(1L, 250L) / tauMs)).coerceIn(0f, 1f)
}

// ----------------------------------------------- 9. neck / jaw blend --

/** Neck gradient shade below jaw under yaw/pitch rotation. */
fun neckShade(relY: Float, yawAmount: Float, gradient: Float): Float {
    val belowJaw = smoothstep01((relY - 0.55f) / 0.45f)
    val turn = yawAmount.coerceIn(0f, 1f)
    return (1f - belowJaw * (0.04f + turn * 0.06f) +
        belowJaw * gradient.coerceIn(-0.35f, 0.35f) * 0.10f)
        .coerceIn(0.86f, 1.06f)
}

// ------------------------------------- 10. motion blur / thermal -----

/** Motion-blur match: fast turns soften edge alpha + widen feather. */
fun motionBlurFeatherScale(velocityNormPerSec: Float): Float =
    (1f + smoothstep01((velocityNormPerSec - 0.6f) / 1.2f) * 0.8f)
        .coerceIn(1f, 1.8f)

fun motionBlurAlphaScale(velocityNormPerSec: Float): Float =
    (1f - smoothstep01((velocityNormPerSec - 0.8f) / 1.4f) * 0.12f)
        .coerceIn(0.88f, 1f)

/** PTS guardrail: monotonic, no backward/jump stamps in recording. */
fun guardedPtsUs(candidateUs: Long, lastPtsUs: Long, maxStepUs: Long = 100_000L): Long {
    if (lastPtsUs < 0L) return max(0L, candidateUs)
    val minPts = lastPtsUs + 1L
    val maxPts = lastPtsUs + maxStepUs
    return candidateUs.coerceIn(minPts, maxPts)
}

/** Frame cadence jitter ms vs target interval. */
fun cadenceJitterMs(actualIntervalMs: Float, targetIntervalMs: Float): Float =
    abs(actualIntervalMs - targetIntervalMs)
