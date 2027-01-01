package com.destinedai.livefaceswap

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * v1.4.7 master-repair pure logic. Every function here is deterministic and
 * unit-tested; the overlay/web layers only apply the numbers.
 *
 * Phone root cause being fixed (v1.4.6): the border ring duplicated the
 * *displaced* oval (coverage 1.055x) and scaled it again by 1.16, so the
 * feather reached 1.224x the oval radius. At the forehead that is a
 * ~0.054 normalised smear above the hairline (~11% of face height) — the
 * overlay read as floating upward, detached from the head. Prediction
 * overshoot (clamp 0.035, ~7.3% of face height) added to it on movement.
 * Interior anchors had zero displacement and the coordinate chain was
 * correct, which is why the face itself tracked but the edge floated.
 */

// ---------------------------------------------------------------- border --

/**
 * Border-ring extension beyond the UNDISPLACED oval, in normalised image
 * units, asymmetric by direction: the forehead gets the least (hairline
 * smear was the v1.4.6 defect), the cheeks the most (join hides in skin),
 * the chin little (no chin bleed onto the neck). [dirY] is the unit
 * direction's y component in screen space (-1 = straight up).
 * Hard cap: no direction ever exceeds 0.02 normalised.
 */
fun borderExtensionNorm(dirY: Float, yawAmount: Float): Float {
    val y = dirY.coerceIn(-1f, 1f)
    val base = when {
        y < 0f -> 0.020f + y * 0.007f   // side 0.020 -> top 0.013
        else -> 0.020f - y * 0.009f     // side 0.020 -> chin 0.011
    }
    val yawTighten = 1f - yawAmount.coerceIn(0f, 1f) * 0.25f
    return (base * yawTighten).coerceIn(0.004f, 0.020f)
}

/**
 * Coverage displacement v1.4.7: outer vertices pushed outward far less
 * than v1.4.6 (0.055) and asymmetrically — forehead/chin barely move so
 * the swapped face stays attached to the skull; cheeks keep enough push
 * to cover the join. Interior (ratio <= 0.55) is exactly undisplaced.
 * Returns a radial scale factor like [coverageDisplacement].
 */
fun coverageDisplacementV147(ratio: Float, dirY: Float, yawAmount: Float): Float {
    val t = ((ratio - 0.55f) / 0.45f).coerceIn(0f, 1f)
    val smooth = t * t * (3f - 2f * t)
    val y = dirY.coerceIn(-1f, 1f)
    val directional = when {
        y < 0f -> 1f + y * 0.62f   // top: 0.38x of cheek push
        else -> 1f - y * 0.45f     // chin: 0.55x
    }
    val amount = (0.028f - yawAmount.coerceIn(0f, 1f) * 0.014f) * directional
    return 1f + amount * smooth
}

/**
 * Total painted extension above the undisplaced forehead oval, normalised:
 * max(displaced oval, border ring). Must stay <= 0.02 (tested) — v1.4.6
 * reached ~0.054. [ovalRyNorm] is the oval semi-height in normalised units.
 */
fun totalTopExtensionNorm(ovalRyNorm: Float, yawAmount: Float): Float {
    val displaced = (coverageDisplacementV147(1f, -1f, yawAmount) - 1f) * ovalRyNorm
    val border = borderExtensionNorm(-1f, yawAmount)
    return max(displaced, border)
}

/**
 * Live-skin edge tint for border-ring vertices: blend the stretched edge
 * texture colour toward the live skin colour so the feather reads as the
 * user's own skin continuing, not a halo of source-photo edge pixels.
 * Returns [r,g,b] 0..255 vertex-colour multipliers (255 = untinted).
 */
fun edgeRingTint(liveR: Float, liveG: Float, liveB: Float, strength: Float): FloatArray {
    val s = strength.coerceIn(0f, 1f)
    fun ch(live: Float): Float {
        // Vertex colour multiplies texture; to pull toward live skin we
        // scale channels by live/mean, bounded so no channel crushes.
        val mean = max(1f, (liveR + liveG + liveB) / 3f)
        val ratio = (live / mean).coerceIn(0.72f, 1.28f)
        return 255f * (1f + (ratio - 1f) * s)
    }
    return floatArrayOf(ch(liveR), ch(liveG), ch(liveB))
}

// ------------------------------------------------------------------ pose --

/** Head pose in degrees. yaw > 0 = nose toward image right. */
data class HeadPose(val yawDeg: Float, val pitchDeg: Float, val rollDeg: Float) {
    val yawAmount: Float get() = (abs(yawDeg) / 60f).coerceIn(0f, 1f)
}

/**
 * Pose from landmark geometry (+ optional MediaPipe z). Yaw from where the
 * nose sits between the cheeks, sharpened by cheek z asymmetry when z is
 * present (near cheek closer to camera). Pitch from nose height between
 * eye line and mouth. Roll from the eye line. Deterministic, no model
 * convention assumptions — this is the sign authority.
 */
fun poseFromLandmarks(landmarks: FloatArray, z: FloatArray?): HeadPose {
    if (landmarks.size < 455 * 2) return HeadPose(0f, 0f, 0f)
    fun x(i: Int) = landmarks[i * 2]
    fun y(i: Int) = landmarks[i * 2 + 1]
    val leftCheekX = x(234); val rightCheekX = x(454); val noseX = x(1)
    val span = rightCheekX - leftCheekX
    var yaw = 0f
    if (abs(span) > 1e-4f) {
        val ratio = ((noseX - leftCheekX) / span).coerceIn(0f, 1f)
        // ratio 0.5 frontal; 0.15/0.85 ~ strong profile. Map to degrees
        // with a soft knee so small turns stay small.
        val t = (ratio - 0.5f) * 2f
        yaw = t * 55f + t * abs(t) * 25f
    }
    if (z != null && z.size > 454) {
        // MediaPipe z: smaller = closer. Turning right brings the left
        // cheek forward. Blend a bounded correction, never override sign.
        val zDiff = (z[454] - z[234]).coerceIn(-0.12f, 0.12f)
        val zYaw = zDiff * 220f
        if (yaw == 0f || (zYaw > 0f) == (yaw > 0f)) {
            yaw = yaw * 0.7f + zYaw * 0.3f
        }
    }
    val eyeY = (y(33) + y(263)) / 2f
    val mouthY = y(13)
    val noseY = y(1)
    var pitch = 0f
    val faceSpanY = mouthY - eyeY
    if (abs(faceSpanY) > 1e-4f) {
        // Frontal nose sits ~55% from eyes to mouth; looking down pushes
        // the ratio up, looking up pulls it down.
        val r = (noseY - eyeY) / faceSpanY
        pitch = ((r - 0.55f) * 90f).coerceIn(-40f, 40f)
    }
    val roll = Math.toDegrees(
        atan2((y(263) - y(33)).toDouble(), (x(263) - x(33)).toDouble())
    ).toFloat().coerceIn(-60f, 60f)
    return HeadPose(yaw.coerceIn(-80f, 80f), pitch, roll)
}

/**
 * Pose magnitudes from the MediaPipe facial transformation matrix
 * (column-major 4x4, as delivered by tasks-vision). Sign conventions vary
 * with mirroring, so this returns magnitudes only; the caller takes signs
 * from [poseFromLandmarks]. Null/garbage matrix -> null (geometry alone).
 */
fun poseMagnitudesFromMatrix(m: FloatArray?): FloatArray? {
    if (m == null || m.size < 16) return null
    // Rotation columns are basis vectors; column 2 is head-forward.
    val r02 = m[8]; val r12 = m[9]; val r22 = m[10]
    val norm = sqrt(r02 * r02 + r12 * r12 + r22 * r22)
    if (norm < 0.5f || norm > 2f || norm.isNaN()) return null
    val yaw = abs(Math.toDegrees(atan2(r02.toDouble(), r22.toDouble())).toFloat())
    val pitch = abs(
        Math.toDegrees(atan2((-r12).toDouble(), hypot(r02, r22).toDouble())).toFloat()
    )
    if (yaw.isNaN() || pitch.isNaN() || yaw > 95f || pitch > 80f) return null
    return floatArrayOf(yaw, pitch)
}

/** Fuse geometry pose (signs) with matrix magnitudes when they agree. */
fun fusePose(geometry: HeadPose, matrixMagnitudes: FloatArray?): HeadPose {
    if (matrixMagnitudes == null) return geometry
    val mYaw = matrixMagnitudes[0]
    val mPitch = matrixMagnitudes[1]
    // Only trust the matrix when broadly consistent with geometry;
    // a mirrored/garbage matrix must not flip the warp.
    val yaw = if (abs(mYaw - abs(geometry.yawDeg)) <= 35f) {
        val sign = if (geometry.yawDeg < 0f) -1f else 1f
        sign * (abs(geometry.yawDeg) * 0.5f + mYaw * 0.5f)
    } else geometry.yawDeg
    val pitch = if (abs(mPitch - abs(geometry.pitchDeg)) <= 30f) {
        val sign = if (geometry.pitchDeg < 0f) -1f else 1f
        sign * (abs(geometry.pitchDeg) * 0.5f + mPitch * 0.5f)
    } else geometry.pitchDeg
    return HeadPose(yaw.coerceIn(-80f, 80f), pitch.coerceIn(-45f, 45f), geometry.rollDeg)
}

/**
 * Pose-aware skull warp offset for one vertex, in face-radius units.
 * [relX]/[relY]: vertex position relative to face centre in oval radii
 * (-1..1). [depth]: landmark z normalised so nose ~ -1 (closest), ears
 * ~ +1; pass 0 when z is unavailable.
 *
 * Effect: as the head turns, the far side foreshortens (compresses toward
 * centre, like a real skull silhouette), the near cheek holds, and depth
 * parallax shifts protruding features (nose) with the turn while the
 * skull edge stays — the overlay reads locked to a 3D head instead of a
 * flat mask sliding. Zero at frontal; bounded everywhere.
 * Returns [offsetX, offsetY] in radii.
 */
fun poseWarpOffset(relX: Float, relY: Float, depth: Float, pose: HeadPose): FloatArray {
    val out = FloatArray(2)
    poseWarpOffsetInto(relX, relY, depth, pose, out)
    return out
}

/** Preallocated hot-path variant (468 calls/frame must not allocate). */
fun poseWarpOffsetInto(relX: Float, relY: Float, depth: Float, pose: HeadPose, out: FloatArray) {
    val yawRad = Math.toRadians(pose.yawDeg.toDouble()).toFloat()
    val pitchRad = Math.toRadians(pose.pitchDeg.toDouble()).toFloat()
    val sinYaw = sin(yawRad)
    val turn = abs(sinYaw)
    if (turn < 0.04f && abs(pitchRad) < 0.04f) { out[0] = 0f; out[1] = 0f; return }
    // Far side = opposite the turn direction.
    val farWeight = ((-relX * signOf(sinYaw)) ).coerceIn(0f, 1f)
    val nearWeight = ((relX * signOf(sinYaw))).coerceIn(0f, 1f)
    // Profile compression: far-side vertices pull toward centre.
    var ox = -relX * farWeight * turn * 0.16f
    // Near cheek slight hold-out so the silhouette does not collapse.
    ox += relX * nearWeight * turn * 0.03f
    // Depth parallax: protruding (depth<0) features travel with the turn,
    // recessed edge stays. Bounded to 0.05 radii.
    ox += sinYaw * (-depth).coerceIn(-1f, 1f) * 0.045f * (1f - abs(relX) * 0.5f)
    // Pitch foreshortening: looking down compresses forehead, up compresses chin.
    val sinPitch = sin(pitchRad)
    var oy = 0f
    if (sinPitch > 0f) { // nose ratio up = looking down
        oy = -relY * (-relY).coerceIn(0f, 1f) * sinPitch * 0.10f
    } else {
        oy = -relY * relY.coerceIn(0f, 1f) * (-sinPitch) * 0.10f
    }
    oy += sinPitch * (-depth).coerceIn(-1f, 1f) * 0.03f
    out[0] = ox.coerceIn(-0.09f, 0.09f); out[1] = oy.coerceIn(-0.07f, 0.07f)
}

private fun signOf(v: Float): Float = when {
    v > 0f -> 1f
    v < 0f -> -1f
    else -> 0f
}

/**
 * Ear/side suppression at extreme yaw: far-edge vertices soften (floor
 * 0.55, never removed — user requirement) so stretched profile texture
 * does not paint a hard patch over the ear/background.
 */
fun sideSuppressionAlpha(relX: Float, pose: HeadPose): Float {
    val turn = abs(sin(Math.toRadians(pose.yawDeg.toDouble()).toFloat()))
    if (turn < 0.55f) return 1f
    val farEdge = (-relX * signOf(pose.yawDeg)).coerceIn(0f, 1f)
    val t = ((turn - 0.55f) / 0.45f).coerceIn(0f, 1f)
    return (1f - farEdge * farEdge * t * 0.45f).coerceIn(0.55f, 1f)
}

/** Normalise raw MediaPipe z to depth -1 (nose) .. +1 (ears), bounded. */
fun normalisedDepth(z: Float, zNose: Float, zEar: Float): Float {
    val span = zEar - zNose
    if (abs(span) < 1e-4f) return 0f
    return (((z - zNose) / span) * 2f - 1f).coerceIn(-1f, 1f)
}

// ------------------------------------------------------------- lag/ghost --

/** Prediction horizon: never more than 30ms (v1.4.6 used up to 60ms). */
fun predictionHorizonMs(dtMs: Long, inferenceMs: Float): Long {
    val fromDt = (dtMs * 3 / 4).coerceIn(0L, 30L)
    val fromInference = inferenceMs.toLong().coerceIn(0L, 30L)
    return min(30L, max(fromDt, min(fromInference, 24L)))
}

/**
 * Velocity-decay gate: when velocity is collapsing or reversing (head
 * stopping / shake turning point), prediction must shrink toward zero or
 * it overshoots into a ghost double. Returns 0..1 multiplier.
 */
fun velocityDecayGate(prevVelocity: Float, velocity: Float): Float {
    val prev = abs(prevVelocity)
    val now = abs(velocity)
    if (now < 1e-4f) return 0f
    if (prevVelocity * velocity < 0f) return 0.15f // reversal
    if (prev < 1e-4f) return 1f
    val ratio = now / prev
    return when {
        ratio >= 0.85f -> 1f
        ratio <= 0.3f -> 0.25f
        else -> 0.25f + (ratio - 0.3f) / 0.55f * 0.75f
    }
}

/**
 * Predicted displacement x + lambda*tau*v (v1.4.8): tau <=30ms,
 * lambda (velocity damping) 0.6, hard-clamped to 0.018 normalised.
 * Below 0.015 norm/s the velocity gate sends lambda to 0 (rest lock,
 * no shake); the decay [gate] additionally shrinks reversals.
 */
const val PREDICTION_LAMBDA = 0.6f
fun predictedDisplacement(velocityPerSec: Float, horizonMs: Long, gate: Float): Float {
    if (abs(velocityPerSec) < 0.015f) return 0f
    val h = horizonMs.coerceIn(0L, 30L) / 1000f
    return (velocityPerSec * h * PREDICTION_LAMBDA * gate.coerceIn(0f, 1f))
        .coerceIn(-0.018f, 0.018f)
}

// -------------------------------------------------------------- occlusion --

/**
 * Per-vertex occlusion alpha from landmark distortion: vertices the model
 * is dragging (hand over face) fade more than stable vertices, feathered
 * by distortion magnitude, floor 0.35 so the face never vanishes in
 * patches. [distortion] is |raw - stabilised| normalised.
 */
fun occlusionVertexAlpha(distortion: Float, globalOcclusionAlpha: Float): Float {
    val d = distortion.coerceIn(0f, 0.12f)
    val local = 1f - (d / 0.12f) * 0.55f
    return (globalOcclusionAlpha.coerceIn(0f, 1f) * local).coerceIn(0.35f, 1f)
}

/**
 * Colour-variance occlusion cue: a hand crossing the face spikes the
 * live region's colour std-dev versus its clean baseline. Returns true
 * only on a strong spike (skin-tone hand over skin still moves variance
 * via fingers/shadow edges).
 */
fun occlusionColourSuspect(stdNow: Float, stdBaseline: Float): Boolean {
    if (stdBaseline < 4f) return false
    return stdNow > stdBaseline * 1.9f + 6f
}

// ------------------------------------------------------------------ mouth --

/**
 * Mouth interior fill colour: source-photo mouth tone when sampled, else
 * a warm dark tone. Never grey (channels always separated, red-dominant)
 * — the v1.4.5 grey hole must be impossible by construction.
 * Returns [r,g,b].
 */
fun mouthFillColour(sampledR: Float, sampledG: Float, sampledB: Float): FloatArray {
    if (sampledR <= 0f && sampledG <= 0f && sampledB <= 0f) {
        return floatArrayOf(74f, 34f, 30f)
    }
    // Darken toward interior shadow, keep warmth, clamp away from grey.
    var r = (sampledR * 0.55f).coerceIn(38f, 130f)
    var g = (sampledG * 0.42f).coerceIn(16f, 84f)
    var b = (sampledB * 0.42f).coerceIn(14f, 80f)
    if (r - g < 14f) r = g + 14f
    if (g - b < 2f) g = b + 2f
    return floatArrayOf(r, g, b)
}

/**
 * Inner-lip feather alpha by mouth openness: lips stay opaque closed,
 * soften slightly as the mouth opens wide so real teeth blend in without
 * a hard lip edge or grey slit. Floor 0.72.
 */
fun lipFeatherAlpha(openness: Float): Float {
    val t = ((openness - 0.18f) / 0.30f).coerceIn(0f, 1f)
    return 1f - t * 0.28f
}

/** Teeth show-through only wide open (existing cull), feathered boundary. */
fun teethBlend(openness: Float): Float =
    ((openness - MOUTH_CULL_OPENNESS) / 0.18f).coerceIn(0f, 1f)

// --------------------------------------------------------------- lighting --

/**
 * Directional lighting gradient from live left/right face luminance:
 * returns strength in -0.18..+0.18 (positive = light from image right).
 * Applied per-vertex so the swapped face is lit from the same side as
 * the real face instead of flat frontal photo lighting.
 */
fun directionalGradient(leftLum: Float, rightLum: Float): Float {
    val mean = max(1f, (leftLum + rightLum) / 2f)
    return ((rightLum - leftLum) / mean * 0.55f).coerceIn(-0.18f, 0.18f)
}

/** Per-vertex shade multiplier for the directional gradient. */
fun vertexShade(relX: Float, gradient: Float): Float =
    (1f + gradient.coerceIn(-0.18f, 0.18f) * relX.coerceIn(-1f, 1f)).coerceIn(0.80f, 1.20f)

/**
 * Highlight roll-off: cap a colour-transfer channel so mapped highlights
 * (source mean + 2 std) never clip past 245 (forehead washout guard).
 * Returns adjusted [scale, offset].
 */
fun highlightRolloff(scale: Float, offset: Float, sourceMean: Float, sourceStd: Float): FloatArray {
    val highlight = sourceMean + 2f * max(0f, sourceStd)
    val mapped = highlight * scale + offset
    if (mapped <= 245f) return floatArrayOf(scale, offset)
    val excess = mapped - 245f
    // Pull offset down first, then scale, both bounded.
    val newOffset = max(offset - excess, -48f)
    val remaining = (highlight * scale + newOffset) - 245f
    val newScale = if (remaining > 0f && highlight > 1f) {
        max(scale - remaining / highlight, 0.70f)
    } else scale
    return floatArrayOf(newScale, newOffset)
}

/** Temporal colour step clamp: tone glides, never pops/flickers. */
fun colourStepClamp(current: Float, target: Float, maxStep: Float): Float {
    val step = maxStep.coerceIn(0.001f, 1f)
    return current + (target - current).coerceIn(-step, step)
}

/**
 * Grain amount matched to live camera noise estimate (std of neighbour
 * differences). Bounded subtle: 0..0.035. A clean source photo over a
 * noisy camera face reads as a sticker; matched grain seats it.
 */
fun grainAmount(noiseStd: Float): Float {
    // v1.4.8: sigma 1.5..4.0 (in 1/255 units), matched to camera noise.
    val sigma = (1.5f + (noiseStd - 2f).coerceAtLeast(0f) * 0.35f).coerceIn(1.5f, 4f)
    return sigma / 255f
}

/** Sharpness match factor from live/source std ratio, bounded. */
fun sharpnessMatch(liveStd: Float, sourceStd: Float): Float {
    if (sourceStd < 4f) return 1f
    return (liveStd / sourceStd).coerceIn(0.85f, 1.15f)
}

// ------------------------------------------------------------ multi-angle --

enum class SourceAngle { FRONT, THREE_QUARTER, SIDE }

/** Classify a source photo by its detected yaw. */
fun classifySourceYaw(yawDeg: Float): SourceAngle = when {
    abs(yawDeg) < 18f -> SourceAngle.FRONT
    abs(yawDeg) < 42f -> SourceAngle.THREE_QUARTER
    else -> SourceAngle.SIDE
}

/** Centre yaw each angle slot represents (for weight falloff). */
fun sourceAngleCentre(angle: SourceAngle): Float = when (angle) {
    SourceAngle.FRONT -> 0f
    SourceAngle.THREE_QUARTER -> 30f
    SourceAngle.SIDE -> 58f
}

/**
 * Auto-select/blend weights for the available source angles at the live
 * yaw. Weights sum to 1; a single photo always gets weight 1 (fully
 * works alone). Two nearest angles cross-blend so turns morph texture
 * instead of popping between photos.
 */
fun sourceWeights(liveYawDeg: Float, available: Set<SourceAngle>): Map<SourceAngle, Float> {
    if (available.isEmpty()) return emptyMap()
    if (available.size == 1) return mapOf(available.first() to 1f)
    val yaw = abs(liveYawDeg)
    val raw = available.associateWith { angle ->
        val d = abs(yaw - sourceAngleCentre(angle))
        // Gaussian falloff, sigma 22 degrees.
        val w = kotlin.math.exp(-(d * d) / (2f * 22f * 22f))
        if (w < 0.02f) 0f else w
    }
    val total = raw.values.sum()
    if (total <= 0f) {
        val nearest = available.minByOrNull { abs(yaw - sourceAngleCentre(it)) }!!
        return mapOf(nearest to 1f)
    }
    return raw.filterValues { it > 0f }.mapValues { it.value / total }
}

/** Dominant angle for recording/single-texture paths (hysteresis-free). */
fun dominantSource(liveYawDeg: Float, available: Set<SourceAngle>): SourceAngle? =
    sourceWeights(liveYawDeg, available).maxByOrNull { it.value }?.key

// ============================================================ v1.4.8 =====
// Gemini-valid improvements. Conflicts judged against proven fixes:
// chunked draws KEPT (256-512 tris/call), opaque interior KEPT (feather
// only outside oval + mouth collar), hair quality gate KEPT (ML mask
// must pass the same gate; never a black box), One-Euro tuned values
// KEPT (see oneEuroEffectiveCutoffHz: beta is Hz per norm/s here, so
// the suggested 0.04-0.15 range is a different unit scale).

private val labScratchA = FloatArray(3)
private val labScratchB = FloatArray(3)
private val labScratchC = FloatArray(3)

fun smoothstep01(t: Float): Float {
    val x = t.coerceIn(0f, 1f)
    return x * x * (3f - 2f * x)
}

// ---------------------------------------------------------- blendshapes --

/** Blendshape order shared by helper -> engine -> overlay (preallocated). */
val BLENDSHAPE_NAMES: Array<String> = arrayOf(
    "jawOpen", "mouthFunnel", "mouthPucker", "browInnerUp",
    "browDownLeft", "browDownRight", "eyeBlinkLeft", "eyeBlinkRight",
    "mouthSmileLeft", "mouthSmileRight"
)
const val BS_JAW_OPEN = 0
const val BS_MOUTH_FUNNEL = 1
const val BS_MOUTH_PUCKER = 2
const val BS_BROW_INNER_UP = 3
const val BS_BROW_DOWN_L = 4
const val BS_BROW_DOWN_R = 5

/** Index of a MediaPipe category name in [BLENDSHAPE_NAMES], or -1. */
fun blendshapeIndex(categoryName: String?): Int {
    if (categoryName == null) return -1
    for (i in BLENDSHAPE_NAMES.indices) if (BLENDSHAPE_NAMES[i] == categoryName) return i
    return -1
}

fun blendshape(values: FloatArray?, index: Int): Float =
    if (values != null && index in values.indices) values[index].coerceIn(0f, 1f) else 0f

// ---------------------------------------------------------------- mouth --

/**
 * Effective mouth openness: landmark geometry fused with jawOpen.
 * Geometry alone lags/under-reads at close range; jawOpen alone can
 * fire on a smile. Max of the two, jaw scaled to openness units.
 */
fun effectiveMouthOpenness(geometryOpenness: Float, jawOpen: Float): Float =
    max(geometryOpenness.coerceIn(0f, 1f), jawOpen.coerceIn(0f, 1f) * 0.55f)

/**
 * Inner-lip cutout scale (toward mouth centroid). Closed/puckered/
 * funnelled mouths shrink the hole so swapped lips meet; a genuinely
 * open jaw opens the full hole so real teeth/tongue show. Bounded
 * 0.12..1.0 — never inverted, never past the inner-lip ring.
 */
fun mouthCutoutScale(effectiveOpenness: Float, funnel: Float, pucker: Float): Float {
    val open = smoothstep01((effectiveOpenness - 0.04f) / 0.26f)
    var scale = 0.12f + open * 0.88f
    scale *= 1f - funnel.coerceIn(0f, 1f) * 0.45f
    scale *= 1f - pucker.coerceIn(0f, 1f) * 0.55f
    return scale.coerceIn(0.10f, 1f)
}

/**
 * Alpha of inner-lip ring vertices: 0 once the mouth is meaningfully
 * open (real teeth show through, no clipPath DIFFERENCE needed), 1
 * fully closed (swapped lips meet, no slit of real lip line). The
 * ramp interpolates across the lip triangles = 2-3px collar feather.
 */
fun mouthInnerAlpha(effectiveOpenness: Float, funnel: Float, pucker: Float): Float {
    val open = smoothstep01((effectiveOpenness - 0.05f) / 0.16f)
    val pursed = max(funnel, pucker).coerceIn(0f, 1f)
    return (1f - open * (1f - pursed * 0.7f)).coerceIn(0f, 1f)
}

/** Mouth interior triangles cull whenever the cutout is active. */
fun mouthCutoutActive(effectiveOpenness: Float): Boolean = effectiveOpenness > 0.05f

/**
 * Warm fill is ONLY an edge fallback under the cutout collar (ring),
 * never a disc over the teeth: alpha fades as the mouth opens wide.
 */
fun mouthFillRingAlpha(effectiveOpenness: Float): Float =
    (0.92f - smoothstep01((effectiveOpenness - 0.08f) / 0.30f) * 0.55f).coerceIn(0.35f, 0.92f)

// ------------------------------------------------- premultiplied colour --

/**
 * Premultiplied vertex colour packed as ARGB ints [a,r,g,b]:
 * R'=R*a etc. Canvas.drawVertices/Skia vertex colours are
 * premultiplied; straight RGB with alpha<1 (v1.4.7 border mid-ring:
 * RGB 255 at alpha ~114) is invalid premultiplied data and renders
 * as a bright/dark halo seam at the cheek. Alpha 0 => RGB exactly 0.
 */
fun premultipliedVertexColour(alpha: Float, r: Float, g: Float, b: Float, out: IntArray) {
    val a = alpha.coerceIn(0f, 1f)
    out[0] = (a * 255f).toInt().coerceIn(0, 255)
    out[1] = (r.coerceIn(0f, 255f) * a).toInt().coerceIn(0, out[0])
    out[2] = (g.coerceIn(0f, 255f) * a).toInt().coerceIn(0, out[0])
    out[3] = (b.coerceIn(0f, 255f) * a).toInt().coerceIn(0, out[0])
}

/** True when a packed ARGB colour respects premultiplication (rgb<=a). */
fun isPremultiplied(argb: Int): Boolean {
    val a = (argb ushr 24) and 0xFF
    return ((argb shr 16) and 0xFF) <= a &&
        ((argb shr 8) and 0xFF) <= a && (argb and 0xFF) <= a
}

// ------------------------------------------------------- cheek feather --

/**
 * Perimeter feather width in pixels: smoothstep profile over
 * 6-10% of face width, scaled by inter-ocular distance (IOD ~0.36
 * face width, so 0.17-0.28 IOD). Cheeks widest, forehead/chin
 * tighter (hairline/neck), yaw tightens. The caller additionally
 * caps forehead extension at 0.02 normalised (v1.4.7 anti-float).
 */
fun featherWidthPx(iodPx: Float, faceWidthPx: Float, dirY: Float, yawAmount: Float): Float {
    val iod = max(1f, iodPx)
    val faceW = max(1f, faceWidthPx)
    val y = dirY.coerceIn(-1f, 1f)
    val fracOfFace = when {
        y < 0f -> 0.065f + y * 0.005f   // forehead 6.0%
        else -> 0.095f - y * 0.025f    // cheek 9.5% -> chin 7.0%
    }
    val byFace = faceW * fracOfFace
    val byIod = iod * (fracOfFace / 0.36f)
    val width = min(byFace, byIod) * (1f - yawAmount.coerceIn(0f, 1f) * 0.25f)
    return width.coerceIn(2f, faceW * 0.10f)
}

/** Smoothstep feather alpha at normalised distance t beyond the oval. */
fun featherProfileAlpha(t: Float): Float = 1f - smoothstep01(t)

// ---------------------------------------------------- canonical / pose --

/**
 * THE canonical vertex transform (one coordinate space): view-pixel
 * landmark -> coverage displacement about the oval centroid -> pose
 * warp offset in oval radii. Border ring, mouth collar and snapshot
 * all derive from these vertices; the transformation matrix
 * translation is never applied (magnitudes only, see
 * poseMagnitudesFromMatrix) and z enters only via the bounded warp,
 * so pitch/translation cannot double-apply.
 */
fun canonicalVertex(
    rawX: Float, rawY: Float, centroidX: Float, centroidY: Float,
    displacement: Float, warpX: Float, warpY: Float,
    ovalRx: Float, ovalRy: Float, out: FloatArray, outOffset: Int
) {
    out[outOffset] = centroidX + (rawX - centroidX) * displacement + warpX * ovalRx
    out[outOffset + 1] = centroidY + (rawY - centroidY) * displacement + warpY * ovalRy
}

/** Pose clamps for the warp: beyond these the mesh must not chase. */
fun clampPose(pose: HeadPose): HeadPose = HeadPose(
    pose.yawDeg.coerceIn(-70f, 70f),
    pose.pitchDeg.coerceIn(-35f, 35f),
    pose.rollDeg.coerceIn(-50f, 50f)
)

/** Depth clamp: normalised z outside [-1,1] is model noise. */
fun clampDepth(depth: Float): Float =
    if (depth.isNaN()) 0f else depth.coerceIn(-1f, 1f)

/**
 * Brow anchoring: brow/forehead vertices take only a fraction of the
 * pose warp (skull-anchored), scaled down further when blendshapes
 * say the brows are actively raised/lowered — landmark motion
 * already carries the expression, warp must not double it.
 */
fun browWarpScale(browInnerUp: Float, browDown: Float): Float =
    (0.40f - max(browInnerUp, browDown).coerceIn(0f, 1f) * 0.20f).coerceIn(0.20f, 0.40f)

val BROW_LANDMARKS: Set<Int> = setOf(
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    336, 296, 334, 293, 300, 276, 283, 282, 295, 285, 10, 338, 297, 332, 284,
    67, 109, 103, 54, 21, 162, 127, 234
)

// ------------------------------------------------------------- One-Euro --

/**
 * Effective One-Euro cutoff (Hz) at a landmark velocity in norm/s.
 * Our beta (3.4) is Hz per (norm/s): at rest cutoff = fcmin 1.9Hz,
 * at 0.3 norm/s head motion ~2.9Hz, at 1 norm/s ~5.3Hz. The
 * suggested beta 0.04-0.15 only matches pixel-space coordinates
 * (velocity ~100-1000 px/s); applying it to normalised coordinates
 * would pin the filter at fcmin and reintroduce swimming lag.
 * Tuned values kept; this function pins the unit conversion in tests.
 */
fun oneEuroEffectiveCutoffHz(minCutoffHz: Float, beta: Float, velocityNormPerSec: Float): Float =
    minCutoffHz + beta * abs(velocityNormPerSec)

// ------------------------------------------------------ yaw hysteresis --

/**
 * Multi-angle weight hysteresis: exponential smoothing with a
 * 125ms time constant so yaw jitter near a blend boundary cannot
 * flicker texture weights frame-to-frame (ghost shimmer). Weights
 * always sum to 1; a single source stays exactly 1.
 */
class YawWeightSmoother(private val tauMs: Float = 125f) {
    private val current = FloatArray(SourceAngle.entries.size)
    private var initialized = false

    fun reset() {
        current.fill(0f)
        initialized = false
    }

    /** Writes smoothed weights indexed by SourceAngle.ordinal. */
    fun update(target: Map<SourceAngle, Float>, dtMs: Long, out: FloatArray) {
        if (!initialized) {
            current.fill(0f)
            for ((angle, w) in target) current[angle.ordinal] = w
            initialized = true
        } else {
            val alpha = 1f - kotlin.math.exp(-dtMs.coerceIn(1L, 250L) / tauMs)
            for (angle in SourceAngle.entries) {
                val t = target[angle] ?: 0f
                current[angle.ordinal] += (t - current[angle.ordinal]) * alpha
            }
        }
        var sum = 0f
        for (v in current) sum += v
        if (sum <= 1e-4f) {
            out.fill(0f)
            if (target.isNotEmpty()) out[target.keys.first().ordinal] = 1f
            return
        }
        for (i in current.indices) out[i] = current[i] / sum
    }
}

// ------------------------------------------------- occlusion discrepancy --

/** sRGB (0..255) -> CIE Lab D65. Returns [L 0..100, a, b]. */
fun srgbToLab(r: Float, g: Float, b: Float, out: FloatArray) {
    fun linearize(c: Float): Float {
        val s = (c / 255f).coerceIn(0f, 1f)
        return if (s <= 0.04045f) s / 12.92f
        else Math.pow(((s + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()
    }
    val rl = linearize(r); val gl = linearize(g); val bl = linearize(b)
    // sRGB D65 matrix -> XYZ, normalised by white point.
    val x = (rl * 0.4124f + gl * 0.3576f + bl * 0.1805f) / 0.95047f
    val y = rl * 0.2126f + gl * 0.7152f + bl * 0.0722f
    val z = (rl * 0.0193f + gl * 0.1192f + bl * 0.9505f) / 1.08883f
    fun f(t: Float): Float =
        if (t > 0.008856f) Math.cbrt(t.toDouble()).toFloat() else 7.787f * t + 16f / 116f
    val fx = f(x); val fy = f(y); val fz = f(z)
    out[0] = 116f * fy - 16f
    out[1] = 500f * (fx - fy)
    out[2] = 200f * (fy - fz)
}

/** Lab -> sRGB (0..255, clamped). Inverse of [srgbToLab]. */
fun labToSrgb(l: Float, a: Float, b: Float, out: FloatArray) {
    val fy = (l + 16f) / 116f
    val fx = fy + a / 500f
    val fz = fy - b / 200f
    fun inv(f: Float): Float {
        val c = f * f * f
        return if (c > 0.008856f) c else (f - 16f / 116f) / 7.787f
    }
    val x = inv(fx) * 0.95047f
    val y = if (l > 903.3f * 0.008856f) {
        val t = (l + 16f) / 116f; t * t * t
    } else l / 903.3f
    val z = inv(fz) * 1.08883f
    val rl = x * 3.2406f + y * -1.5372f + z * -0.4986f
    val gl = x * -0.9689f + y * 1.8758f + z * 0.0415f
    val bl = x * 0.0557f + y * -0.2040f + z * 1.0570f
    fun encode(c: Float): Float {
        val v = c.coerceIn(0f, 1f)
        val s = if (v <= 0.0031308f) 12.92f * v
        else 1.055f * Math.pow(v.toDouble(), 1.0 / 2.4).toFloat() - 0.055f
        return (s * 255f).coerceIn(0f, 255f)
    }
    out[0] = encode(rl); out[1] = encode(gl); out[2] = encode(bl)
}

fun labDistance(lab1: FloatArray, lab2: FloatArray): Float {
    val dl = lab1[0] - lab2[0]; val da = lab1[1] - lab2[1]; val db = lab1[2] - lab2[2]
    return sqrt(dl * dl + da * da + db * db)
}

/**
 * Occlusion discrepancy alpha for one skin vertex: live colour vs
 * expected skin (Lab deviation from the live skin median/mean) plus
 * local texture deviation. Normal skin/lighting (dLab <= 14, texture
 * near baseline) stays exactly 1 — no false fade. A hand/object
 * (dLab >= 40 or texture std >= 2.2x baseline) fades to the 0.35
 * floor, smoothstep in between. Feature vertices are excluded by
 * the caller (lips/eyes legitimately deviate from skin).
 */
fun occlusionDiscrepancyAlpha(
    liveR: Float, liveG: Float, liveB: Float,
    skinR: Float, skinG: Float, skinB: Float,
    localStd: Float, baselineStd: Float
): Float {
    // Scratch reuse: caller serialises (overlay stateLock / tests).
    srgbToLab(liveR, liveG, liveB, labScratchA)
    srgbToLab(skinR, skinG, skinB, labScratchB)
    val liveLab = labScratchA; val skinLab = labScratchB
    val dLab = labDistance(liveLab, skinLab)
    val colourTerm = smoothstep01((dLab - 14f) / 26f)
    val textureTerm = if (baselineStd > 3f) {
        smoothstep01((localStd / baselineStd - 1.35f) / 0.85f)
    } else 0f
    val score = max(colourTerm, textureTerm * 0.85f)
    return (1f - score * 0.65f).coerceIn(0.35f, 1f)
}

/**
 * Dilate+feather a discrepancy alpha grid: each cell takes a blend
 * toward the minimum of its 3x3 neighbourhood, so a hand edge fades
 * a cell beyond the detected region instead of a hard alpha step.
 * [grid] row-major [cols]x[rows], written into [out] (preallocated).
 */
fun dilateAlphaGrid(grid: FloatArray, cols: Int, rows: Int, out: FloatArray) {
    for (y in 0 until rows) {
        for (x in 0 until cols) {
            var minNeighbour = 1f
            for (dy in -1..1) for (dx in -1..1) {
                val nx = (x + dx).coerceIn(0, cols - 1)
                val ny = (y + dy).coerceIn(0, rows - 1)
                minNeighbour = min(minNeighbour, grid[ny * cols + nx])
            }
            val centre = grid[y * cols + x]
            out[y * cols + x] = min(centre, centre * 0.55f + minNeighbour * 0.45f)
        }
    }
}

// ----------------------------------------------------- Reinhard in Lab --

/**
 * Reinhard transfer in Lab (v1.4.8): source skin mean/std mapped
 * toward live skin with kL=0.3, ka=kb=0.65 (lighting moves less
 * than chroma so identity survives), std ratio clamped 0.65..1.45.
 * Returns RGB affine [scaleR, offsetR, scaleG, offsetG, scaleB,
 * offsetB] for the paint colour matrix: target mean from the Lab
 * shift, per-channel scale from the clamped std ratio. Written
 * into [out] (preallocated, no per-frame allocation).
 */
fun reinhardLabTransfer(source: ColourStats, live: ColourStats, out: FloatArray) {
    srgbToLab(source.meanR, source.meanG, source.meanB, labScratchA)
    srgbToLab(live.meanR, live.meanG, live.meanB, labScratchB)
    val tL = labScratchA[0] + (labScratchB[0] - labScratchA[0]) * 0.30f
    val tA = labScratchA[1] + (labScratchB[1] - labScratchA[1]) * 0.65f
    val tB = labScratchA[2] + (labScratchB[2] - labScratchA[2]) * 0.65f
    labToSrgb(tL, tA, tB, labScratchC)
    val targetRgb = labScratchC
    fun channel(index: Int, srcMean: Float, srcStd: Float, liveStd: Float, targetMean: Float) {
        val rawScale = if (srcStd > 8f) liveStd / srcStd else 1f
        val scale = (1f + (rawScale.coerceIn(0.65f, 1.45f) - 1f) * 0.55f)
            .coerceIn(0.82f, 1.22f)
        out[index] = scale
        out[index + 1] = (targetMean - srcMean * scale).coerceIn(-38f, 38f)
    }
    channel(0, source.meanR, source.stdR, live.stdR, targetRgb[0])
    channel(2, source.meanG, source.stdG, live.stdG, targetRgb[1])
    channel(4, source.meanB, source.stdB, live.stdB, targetRgb[2])
}

/** Skin-sample landmark filter: exclude lips/eyes/brows from stats. */
fun isSkinSampleLandmark(index: Int): Boolean =
    index !in SKIN_EXCLUDE_LANDMARKS

private val SKIN_EXCLUDE_LANDMARKS: Set<Int> = setOf(
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17,
    84, 181, 91, 146, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324,
    318, 402, 317, 14, 87, 178, 88, 95,
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    336, 296, 334, 293, 300, 276, 283, 282, 295, 285
)

/** Grain midtone weight 4L(1-L): grain hides in shadows/highlights. */
fun grainMidtoneWeight(luminance01: Float): Float {
    val l = luminance01.coerceIn(0f, 1f)
    return 4f * l * (1f - l)
}

// ------------------------------------------------ hair ML segmenter -----

/**
 * Hair segmenter feasibility (v1.4.8, verified in tasks-vision
 * 0.10.21 AAR): ImageSegmenter API present (IMAGE/LIVE_STREAM,
 * confidence + category masks). Model: MediaPipe hair_segmenter
 * float32 v1, 781,618 bytes, Apache-2.0, official storage URL
 * below, SHA-256 pinned in build.gradle.kts (download task verifies
 * before bundling; mismatch fails the build, never bundles junk).
 * Run ONCE on the uploaded photo (not per live frame): zero live
 * latency, no competition with the landmarker. The ML matte must
 * still pass the same quality gate as the heuristic matte; on any
 * failure the heuristic path runs, and if that gates off, no hair
 * layer (own hair shows) — never a black box.
 */
const val HAIR_MODEL_ASSET = "hair_segmenter.tflite"
const val HAIR_MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/" +
        "hair_segmenter/float32/1/hair_segmenter.tflite"
const val HAIR_MODEL_BYTES = 781_618L

/** Hysteresis threshold for segmenter confidence -> hair alpha. */
fun hairConfidenceAlpha(p: Float): Float = when {
    p >= 0.65f -> 1f
    p <= 0.35f -> 0f
    else -> smoothstep01((p - 0.35f) / 0.30f)
}

/**
 * Quality gate for an ML hair matte, same spirit as
 * [hairMatteAccepted]: kept fraction sane, border/eye-band alpha
 * near zero, mean kept confidence high. Anything else -> reject.
 */
fun hairMlMatteAccepted(
    keptFraction: Float, borderAlpha: Float, eyeBandAlpha: Float,
    meanKeptConfidence: Float, sourceFaceWidthFrac: Float
): Boolean {
    if (sourceFaceWidthFrac < 0.18f || sourceFaceWidthFrac > 0.70f) return false
    if (keptFraction < 0.04f || keptFraction > 0.50f) return false
    if (borderAlpha > 0.08f) return false
    if (eyeBandAlpha > 0.02f) return false
    if (meanKeptConfidence < 0.60f) return false
    return true
}

/**
 * Scheduling gate if live segmentation is ever enabled: every 3rd
 * frame (~10Hz at 30fps), never while a landmarker inference is in
 * flight, cached mask warped on skipped frames. v1.4.8 runs the
 * segmenter on the photo only; this pins the live policy in tests.
 */
fun segmenterShouldRun(frameIndex: Long, landmarkerBusy: Boolean): Boolean =
    !landmarkerBusy && frameIndex % 3L == 0L

// ------------------------------------------- flawless checklist v1.4.8 --

/**
 * Blink symmetry: if |blinkL-blinkR| > 0.08, the less-closed eye
 * gets a bounded extra closure correction (fraction of eye height)
 * so blinks read symmetric without forcing a wink shut. Returns
 * [correctionL, correctionR], each 0..0.35.
 */
fun blinkSymmetryCorrection(blinkL: Float, blinkR: Float, out: FloatArray) {
    val l = blinkL.coerceIn(0f, 1f)
    val r = blinkR.coerceIn(0f, 1f)
    val delta = abs(l - r)
    out[0] = 0f; out[1] = 0f
    if (delta <= 0.08f) return
    val correction = ((delta - 0.08f) * 0.6f).coerceIn(0f, 0.35f)
    if (l < r) out[0] = correction else out[1] = correction
}

/** Closure/reopen smoothing alpha: fast close, slightly slower reopen. */
fun blinkSmoothingAlpha(closing: Boolean, dtMs: Long): Float =
    smoothingAlpha(if (closing) 0.65f else 0.45f, dtMs)

const val BS_EYE_BLINK_L = 6
const val BS_EYE_BLINK_R = 7

/** Warm-ivory guard: saturation (max-min)/max of a colour, 0..1. */
fun colourSaturation(r: Float, g: Float, b: Float): Float {
    val maxC = max(r, max(g, b))
    if (maxC <= 0f) return 0f
    return (maxC - min(r, min(g, b))) / maxC
}

/**
 * Tongue depth shading alpha: only past openness 0.35 does the
 * mouth interior need depth darkening at the collar; closed lips
 * get exactly 0 (no bleed).
 */
fun tongueDepthAlpha(effectiveOpenness: Float): Float =
    smoothstep01((effectiveOpenness - 0.35f) / 0.25f) * 0.35f

/** Hairline contact AO: strip width px (6-12 @1080p, scaled) + alpha. */
fun hairlineAoWidthPx(faceWidthPx: Float): Float =
    (faceWidthPx * 0.018f).coerceIn(3f, 12f)

fun hairlineAoAlpha(): Float = 0.14f // -14% luma, inside -8..-18%

/** Fringe/hair layer alpha clamp 0.15..0.85 of full presence alpha. */
fun fringeAlpha(presenceAlpha: Float): Float =
    (presenceAlpha.coerceIn(0f, 1f) * 0.85f).coerceIn(0f, 0.85f)

/**
 * Expression gain by landmark class: mouth/eyes move freely (1.0),
 * nose/brow identity landmarks are damped (0.5) in prediction so
 * identity geometry does not swim.
 */
fun expressionPredictionGain(index: Int): Float = when {
    index in BROW_LANDMARKS -> 0.5f
    index in NOSE_LANDMARKS -> 0.5f
    else -> 1f
}

val NOSE_LANDMARKS: Set<Int> = setOf(
    168, 6, 197, 195, 5, 4, 1, 2, 98, 97, 326, 327, 64, 294, 115, 344
)

/**
 * Graceful degradation tier from conditions: 0 full, 1 reduced
 * (extreme pose OR low light OR fast motion), 2 minimal (several
 * combined). Caller reduces grain/colour strength, never removes
 * the face.
 */
fun degradationTier(yawAmount: Float, meanLuminance: Float, velocityNormPerSec: Float): Int {
    var score = 0
    if (yawAmount > 0.85f) score++
    if (meanLuminance in 0.1f..45f) score++ // low light / backlight crush
    if (velocityNormPerSec > 1.2f) score++
    return score.coerceIn(0, 2)
}

/**
 * Thermal quality ladder: PowerManager thermal headroom >=1.0 means
 * throttling is imminent — step analysis quality down; <0.7 is
 * comfortable. Returns target level 0..2 (never above current+1
 * per call, caller applies cooldown).
 */
fun thermalQualityLevel(headroom: Float, currentLevel: Int): Int = when {
    headroom.isNaN() || headroom < 0f -> currentLevel
    headroom >= 1.0f -> min(2, currentLevel + 1)
    headroom >= 0.85f -> max(currentLevel, 1)
    else -> currentLevel
}

/** Perf budget: p95 frame time vs 26ms target (30fps with headroom). */
fun perfWithinBudget(p95FrameMs: Float): Boolean = p95FrameMs <= 26f

/** Voice-lip sync offset audit: DSP delay minus compensation, ms. */
fun lipSyncOffsetMs(dspDelayMs: Float, compensationMs: Float): Float =
    dspDelayMs - compensationMs

fun lipSyncWithinTolerance(offsetMs: Float): Boolean = offsetMs in -25f..45f

/**
 * Recording bitrate audit: 720p-class 6-8Mbps, 1080p-class
 * 12-18Mbps, scaled by pixel count from the 720x960/8Mbps anchor
 * and clamped to the class band.
 */
fun recordingBitrateBps(width: Int, height: Int): Int {
    val pixels = width.toLong() * height.toLong()
    val scaled = (8_000_000L * pixels / (720L * 960L)).toInt()
    return if (min(width, height) >= 1000) {
        scaled.coerceIn(12_000_000, 18_000_000)
    } else {
        scaled.coerceIn(6_000_000, 14_000_000)
    }
}
