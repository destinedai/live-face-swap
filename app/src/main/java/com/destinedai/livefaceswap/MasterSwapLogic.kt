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
    val yawRad = Math.toRadians(pose.yawDeg.toDouble()).toFloat()
    val pitchRad = Math.toRadians(pose.pitchDeg.toDouble()).toFloat()
    val sinYaw = sin(yawRad)
    val turn = abs(sinYaw)
    if (turn < 0.04f && abs(pitchRad) < 0.04f) return floatArrayOf(0f, 0f)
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
    return floatArrayOf(ox.coerceIn(-0.09f, 0.09f), oy.coerceIn(-0.07f, 0.07f))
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

/** Predicted displacement, hard-clamped to 0.018 normalised (was 0.035). */
fun predictedDisplacement(velocityPerSec: Float, horizonMs: Long, gate: Float): Float {
    val h = horizonMs.coerceIn(0L, 30L) / 1000f
    return (velocityPerSec * h * gate.coerceIn(0f, 1f)).coerceIn(-0.018f, 0.018f)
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
fun grainAmount(noiseStd: Float): Float =
    ((noiseStd - 1.5f) / 220f).coerceIn(0f, 0.035f)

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
