package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** v1.4.7 master repair: deterministic proof for every new mechanism. */
class MasterSwapLogicTest {

    private fun face(noseRatio: Float, noseYR: Float = 0.55f): FloatArray {
        val lm = FloatArray(468 * 2) { 0.5f }
        fun set(i: Int, x: Float, y: Float) { lm[i * 2] = x; lm[i * 2 + 1] = y }
        set(234, 0.25f, 0.5f); set(454, 0.75f, 0.5f)
        set(1, 0.25f + noseRatio * 0.5f, 0.35f + noseYR * 0.3f)
        set(33, 0.38f, 0.35f); set(263, 0.62f, 0.35f)
        set(13, 0.5f, 0.65f); set(10, 0.5f, 0.15f); set(152, 0.5f, 0.85f)
        return lm
    }

    @Test
    fun `border extension asymmetric and capped at 0_02`() {
        assertEquals(0.013f, borderExtensionNorm(-1f, 0f), 0.0005f) // forehead least
        assertEquals(0.020f, borderExtensionNorm(0f, 0f), 0.0005f)  // cheek most
        assertEquals(0.011f, borderExtensionNorm(1f, 0f), 0.0005f)  // chin little
        for (yaw in listOf(0f, 0.5f, 1f)) {
            var dirY = -1f
            while (dirY <= 1f) {
                assertTrue(borderExtensionNorm(dirY, yaw) <= 0.020f)
                dirY += 0.1f
            }
        }
        // Total top extension (displaced oval vs border) <= 0.02 for
        // realistic oval semi-heights; v1.4.6 reached ~0.054.
        for (ry in listOf(0.15f, 0.24f, 0.35f)) {
            assertTrue(totalTopExtensionNorm(ry, 0f) <= 0.020f)
            assertTrue(totalTopExtensionNorm(ry, 1f) <= 0.020f)
        }
    }

    @Test
    fun `coverage v147 interior zero forehead small cheek larger`() {
        assertEquals(1f, coverageDisplacementV147(0.2f, -1f, 0f), 0.0001f)
        assertEquals(1f, coverageDisplacementV147(0.55f, 0f, 0f), 0.0001f)
        val top = coverageDisplacementV147(1f, -1f, 0f)
        val cheek = coverageDisplacementV147(1f, 0f, 0f)
        val chin = coverageDisplacementV147(1f, 1f, 0f)
        assertTrue(top < chin && chin < cheek)
        assertTrue("top push tiny: $top", top < 1.012f)
        assertTrue(cheek in 1.02f..1.03f)
    }

    @Test
    fun `pose from landmarks yaw pitch roll signs`() {
        assertTrue(abs(poseFromLandmarks(face(0.5f), null).yawDeg) < 3f)
        assertTrue(poseFromLandmarks(face(0.75f), null).yawDeg > 25f)
        assertTrue(poseFromLandmarks(face(0.25f), null).yawDeg < -25f)
        assertTrue(poseFromLandmarks(face(0.5f, 0.75f), null).pitchDeg > 5f)
        assertTrue(poseFromLandmarks(face(0.5f, 0.35f), null).pitchDeg < -5f)
        // z asymmetry sharpens but never flips sign.
        val z = FloatArray(468) { 0f }; z[234] = -0.05f; z[454] = 0.05f
        assertTrue(poseFromLandmarks(face(0.6f), z).yawDeg > 0f)
    }

    @Test
    fun `matrix magnitudes parsed and fused safely`() {
        // Identity rotation (column-major) = frontal.
        val identity = floatArrayOf(
            1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f
        )
        val mag = poseMagnitudesFromMatrix(identity)!!
        assertEquals(0f, mag[0], 0.01f)
        // 40-degree yaw about Y: forward column = (sin40, 0, cos40).
        val s = kotlin.math.sin(Math.toRadians(40.0)).toFloat()
        val c = kotlin.math.cos(Math.toRadians(40.0)).toFloat()
        val yawed = floatArrayOf(
            c, 0f, -s, 0f, 0f, 1f, 0f, 0f, s, 0f, c, 0f, 0f, 0f, 0f, 1f
        )
        assertEquals(40f, poseMagnitudesFromMatrix(yawed)!![0], 0.5f)
        assertEquals(null, poseMagnitudesFromMatrix(null))
        assertEquals(null, poseMagnitudesFromMatrix(FloatArray(16)))
        // Fusion keeps geometry sign; garbage magnitude ignored.
        val geo = HeadPose(-30f, 0f, 0f)
        assertTrue(fusePose(geo, floatArrayOf(40f, 0f)).yawDeg < 0f)
        assertEquals(-30f, fusePose(geo, floatArrayOf(90f, 0f)).yawDeg, 0.01f)
    }

    @Test
    fun `pose warp frontal zero far side compresses bounded`() {
        val frontal = HeadPose(0f, 0f, 0f)
        val o = poseWarpOffset(-0.9f, 0f, 0.5f, frontal)
        assertEquals(0f, o[0], 0.001f); assertEquals(0f, o[1], 0.001f)
        val turned = HeadPose(50f, 0f, 0f) // nose toward image right
        val far = poseWarpOffset(-0.9f, 0f, 0.8f, turned)
        val near = poseWarpOffset(0.9f, 0f, 0.8f, turned)
        val nose = poseWarpOffset(0.2f, 0f, -1f, turned)
        // Far edge pulls toward centre (+x), near edge holds, nose travels.
        assertTrue("far compresses: ${far[0]}", far[0] > 0.03f)
        assertTrue(abs(near[0]) < abs(far[0]))
        assertTrue("nose parallax: ${nose[0]}", nose[0] > 0.02f)
        for (yaw in -80..80 step 10) {
            for (relX in listOf(-1f, -0.5f, 0f, 0.5f, 1f)) {
                val w = poseWarpOffset(relX, 0.5f, 1f, HeadPose(yaw.toFloat(), 30f, 0f))
                assertTrue(abs(w[0]) <= 0.09f && abs(w[1]) <= 0.07f)
            }
        }
        // Side suppression: floor 0.55, never removes the side.
        assertEquals(1f, sideSuppressionAlpha(-1f, HeadPose(20f, 0f, 0f)), 0.001f)
        val extreme = sideSuppressionAlpha(-1f, HeadPose(75f, 0f, 0f))
        assertTrue(extreme in 0.55f..0.75f)
        assertEquals(1f, sideSuppressionAlpha(1f, HeadPose(75f, 0f, 0f)), 0.001f)
    }

    @Test
    fun `prediction horizon clamp and decay gate`() {
        assertTrue(predictionHorizonMs(100L, 80f) <= 30L)
        assertTrue(predictionHorizonMs(33L, 20f) in 20L..30L)
        assertEquals(0.018f, predictedDisplacement(5f, 30L, 1f), 0.0001f)
        assertEquals(-0.018f, predictedDisplacement(-5f, 30L, 1f), 0.0001f)
        assertEquals(1f, velocityDecayGate(1f, 1f), 0.001f)
        assertTrue(velocityDecayGate(1f, 0.2f) < 0.3f)   // stopping
        assertTrue(velocityDecayGate(1f, -1f) < 0.2f)    // reversal
        assertEquals(0f, velocityDecayGate(1f, 0f), 0.001f)
    }

    @Test
    fun `simulated lag shake overshoot bounded v147 vs v146`() {
        // Head shake: sinusoid centroid, 30fps, stabilizer + prediction.
        // Measure worst overshoot past the true position at turning points.
        fun simulate(horizonMs: Long): Float {
            val stab = LandmarkStabilizer(1)
            val raw = FloatArray(2); val out = FloatArray(2)
            val expr = booleanArrayOf(false)
            var worst = 0f
            for (frame in 0 until 240) {
                val t = frame / 30f
                val truth = 0.5f + 0.08f * kotlin.math.sin(t * 2f * Math.PI.toFloat() * 1.6f)
                raw[0] = truth; raw[1] = 0.5f
                if (frame == 0) stab.reset(raw, 1)
                stab.stabilize(raw, out, 1, 33L, expr)
                stab.predict(out, 1, horizonMs)
                // Overshoot = predicted beyond the sinusoid amplitude.
                worst = maxOf(worst, abs(out[0] - 0.5f) - 0.08f)
            }
            return worst
        }
        val v147 = simulate(predictionHorizonMs(33L, 20f))
        assertTrue("overshoot $v147 must stay under 0.01", v147 < 0.01f)
        // Rest: no shake introduced.
        val stab = LandmarkStabilizer(1)
        val raw = floatArrayOf(0.5f, 0.5f); val out = floatArrayOf(0.5f, 0.5f)
        stab.reset(raw, 1)
        repeat(60) {
            stab.stabilize(raw, out, 1, 33L, booleanArrayOf(false))
            stab.predict(out, 1, 30L)
        }
        assertEquals(0.5f, out[0], 0.001f)
    }

    @Test
    fun `occlusion vertex alpha and colour suspect`() {
        assertEquals(1f, occlusionVertexAlpha(0f, 1f), 0.001f)
        assertTrue(occlusionVertexAlpha(0.12f, 1f) in 0.35f..0.5f)
        assertTrue(occlusionVertexAlpha(0.12f, 0.75f) >= 0.35f)
        assertFalse(occlusionColourSuspect(20f, 18f))
        assertTrue(occlusionColourSuspect(45f, 18f))
        assertFalse(occlusionColourSuspect(45f, 2f)) // no baseline yet
    }

    @Test
    fun `mouth fill never grey lip feather bounded`() {
        val fallback = mouthFillColour(0f, 0f, 0f)
        assertTrue(fallback[0] - fallback[1] >= 14f)
        for (sample in listOf(
            floatArrayOf(200f, 200f, 200f), // grey sample must warm up
            floatArrayOf(160f, 90f, 80f),
            floatArrayOf(90f, 60f, 55f)
        )) {
            val c = mouthFillColour(sample[0], sample[1], sample[2])
            assertTrue("warm: ${c.toList()}", c[0] - c[1] >= 14f && c[1] >= c[2])
            assertTrue(c[0] <= 144f)
        }
        assertEquals(1f, lipFeatherAlpha(0f), 0.001f)
        assertTrue(lipFeatherAlpha(0.6f) in 0.72f..0.8f)
        assertEquals(0f, teethBlend(0.2f), 0.001f)
        assertEquals(1f, teethBlend(0.6f), 0.001f)
    }

    @Test
    fun `lighting gradient rolloff grain bounds`() {
        assertEquals(0f, directionalGradient(120f, 120f), 0.001f)
        assertTrue(directionalGradient(80f, 160f) > 0.1f)
        assertTrue(directionalGradient(200f, 40f) >= -0.18f)
        assertTrue(vertexShade(1f, 0.18f) <= 1.20f)
        assertTrue(vertexShade(-1f, 0.18f) >= 0.80f)
        // Highlight roll-off: mapped mean+2std never past 245.
        val r = highlightRolloff(1.22f, 38f, 190f, 40f)
        assertTrue((190f + 80f) * r[0] + r[1] <= 245.5f)
        val ok = highlightRolloff(1f, 0f, 120f, 20f)
        assertEquals(1f, ok[0], 0.001f); assertEquals(0f, ok[1], 0.001f)
        assertEquals(0f, grainAmount(1f), 0.001f)
        assertTrue(grainAmount(9f) in 0.01f..0.035f)
        assertTrue(grainAmount(100f) <= 0.035f)
        assertEquals(1.012f, colourStepClamp(1f, 1.2f, 0.012f), 0.0001f)
        assertTrue(sharpnessMatch(60f, 20f) <= 1.15f)
    }

    @Test
    fun `multi angle classify weights single photo full`() {
        assertEquals(SourceAngle.FRONT, classifySourceYaw(5f))
        assertEquals(SourceAngle.THREE_QUARTER, classifySourceYaw(-30f))
        assertEquals(SourceAngle.SIDE, classifySourceYaw(55f))
        val single = sourceWeights(50f, setOf(SourceAngle.FRONT))
        assertEquals(1f, single[SourceAngle.FRONT]!!, 0.001f)
        val all = setOf(SourceAngle.FRONT, SourceAngle.THREE_QUARTER, SourceAngle.SIDE)
        for (yaw in listOf(0f, 15f, 30f, 45f, 60f, -45f)) {
            val w = sourceWeights(yaw, all)
            assertEquals(1f, w.values.sum(), 0.01f)
        }
        assertEquals(SourceAngle.FRONT, dominantSource(0f, all))
        assertEquals(SourceAngle.THREE_QUARTER, dominantSource(30f, all))
        assertEquals(SourceAngle.SIDE, dominantSource(58f, all))
        // Cross-blend at 15 degrees: both neighbours present.
        val blend = sourceWeights(15f, all)
        assertTrue((blend[SourceAngle.FRONT] ?: 0f) > 0.2f)
        assertTrue((blend[SourceAngle.THREE_QUARTER] ?: 0f) > 0.2f)
    }

    @Test
    fun `edge ring tint bounded toward live skin`() {
        val tint = edgeRingTint(150f, 100f, 75f, 0.8f)
        assertTrue(tint[0] > tint[1] && tint[1] > tint[2])
        assertTrue(tint.all { it in 150f..330f })
        val neutral = edgeRingTint(120f, 120f, 120f, 0.8f)
        assertEquals(255f, neutral[0], 0.5f)
    }
}
