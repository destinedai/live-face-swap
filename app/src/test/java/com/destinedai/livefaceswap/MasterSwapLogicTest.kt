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
        // v1.4.8 grain sigma 1.5..4 /255, always present, noise-matched.
        assertEquals(1.5f / 255f, grainAmount(1f), 0.0005f)
        assertTrue(grainAmount(9f) in 0.01f..0.016f)
        assertEquals(4f / 255f, grainAmount(100f), 0.0005f)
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

    // ------------------------------------------------------ v1.4.8 ---

    @Test
    fun `mouth cutout blendshape scaled alpha zero open`() {
        assertEquals(0.55f, effectiveMouthOpenness(0.1f, 1f), 0.001f)
        assertEquals(0.4f, effectiveMouthOpenness(0.4f, 0.2f), 0.001f)
        // Closed: tiny hole, opaque inner ring (lips meet).
        assertTrue(mouthCutoutScale(0f, 0f, 0f) <= 0.15f)
        assertEquals(1f, mouthInnerAlpha(0f, 0f, 0f), 0.001f)
        assertFalse(mouthCutoutActive(0.02f))
        // Open jaw: full hole, alpha exactly 0 (real teeth show).
        assertEquals(1f, mouthCutoutScale(0.5f, 0f, 0f), 0.001f)
        assertEquals(0f, mouthInnerAlpha(0.5f, 0f, 0f), 0.001f)
        assertTrue(mouthCutoutActive(0.2f))
        // Funnel/pucker shrink the hole and keep lip alpha up.
        assertTrue(mouthCutoutScale(0.5f, 1f, 0f) < 0.6f)
        assertTrue(mouthCutoutScale(0.5f, 0f, 1f) < 0.5f)
        assertTrue(mouthInnerAlpha(0.5f, 0f, 1f) > 0.5f)
        // Fill ring alpha fades wide open (never a disc over teeth).
        assertTrue(mouthFillRingAlpha(0f) > mouthFillRingAlpha(0.6f))
        assertTrue(mouthFillRingAlpha(0.6f) >= 0.35f)
        // Blendshape name mapping.
        assertEquals(BS_JAW_OPEN, blendshapeIndex("jawOpen"))
        assertEquals(BS_MOUTH_PUCKER, blendshapeIndex("mouthPucker"))
        assertEquals(-1, blendshapeIndex("nope"))
        assertEquals(0f, blendshape(null, BS_JAW_OPEN), 0.001f)
    }

    @Test
    fun `premultiplied vertex colour never exceeds alpha`() {
        val out = IntArray(4)
        premultipliedVertexColour(0.45f, 255f, 255f, 255f, out)
        assertTrue(out[1] <= out[0] && out[2] <= out[0] && out[3] <= out[0])
        premultipliedVertexColour(0f, 255f, 200f, 100f, out)
        assertTrue(out.all { it == 0 }) // alpha 0 => RGB exactly 0, no halo
        premultipliedVertexColour(1f, 200f, 150f, 100f, out)
        assertEquals(255, out[0]); assertEquals(200, out[1])
        assertTrue(isPremultiplied((114 shl 24) or (114 shl 16) or (100 shl 8) or 90))
        assertFalse(isPremultiplied((114 shl 24) or (255 shl 16) or (255 shl 8) or 255))
    }

    @Test
    fun `feather width 6 to 10 percent face smoothstep profile`() {
        val faceW = 400f; val iod = 144f
        val cheek = featherWidthPx(iod, faceW, 0f, 0f)
        val forehead = featherWidthPx(iod, faceW, -1f, 0f)
        val chin = featherWidthPx(iod, faceW, 1f, 0f)
        assertTrue("cheek $cheek", cheek / faceW in 0.06f..0.10f)
        assertTrue(forehead < cheek && chin < cheek)
        assertTrue(featherWidthPx(iod, faceW, 0f, 1f) < cheek) // yaw tightens
        assertEquals(1f, featherProfileAlpha(0f), 0.001f)
        assertEquals(0.5f, featherProfileAlpha(0.5f), 0.001f)
        assertEquals(0f, featherProfileAlpha(1f), 0.001f)
        // Smoothstep slope zero at both ends (no seam kink).
        assertTrue(featherProfileAlpha(0.05f) > 0.99f)
        assertTrue(featherProfileAlpha(0.95f) < 0.01f)
    }

    @Test
    fun `canonical vertex single transform pose and depth clamped`() {
        val out = FloatArray(2)
        canonicalVertex(110f, 90f, 100f, 100f, 1f, 0f, 0f, 50f, 60f, out, 0)
        assertEquals(110f, out[0], 0.001f); assertEquals(90f, out[1], 0.001f)
        canonicalVertex(110f, 90f, 100f, 100f, 1.02f, 0.1f, -0.1f, 50f, 60f, out, 0)
        assertEquals(115.2f, out[0], 0.01f); assertEquals(83.8f, out[1], 0.01f)
        val clamped = clampPose(HeadPose(90f, -60f, 80f))
        assertEquals(70f, clamped.yawDeg, 0.001f)
        assertEquals(-35f, clamped.pitchDeg, 0.001f)
        assertEquals(50f, clamped.rollDeg, 0.001f)
        assertEquals(0f, clampDepth(Float.NaN), 0.001f)
        assertEquals(1f, clampDepth(5f), 0.001f)
        // Brow anchoring: active brows -> less warp (no double-apply).
        assertTrue(browWarpScale(1f, 0f) < browWarpScale(0f, 0f))
        assertTrue(browWarpScale(0f, 0f) in 0.2f..0.4f)
    }

    @Test
    fun `prediction lambda damping velocity gate one euro units`() {
        // lambda 0.6: moderate velocity displacement damped, not raw.
        val raw = 0.5f * 0.030f
        assertEquals(raw * PREDICTION_LAMBDA, predictedDisplacement(0.5f, 30L, 1f), 0.0005f)
        assertTrue(PREDICTION_LAMBDA in 0.4f..0.75f)
        // Below 0.015 norm/s: lambda -> 0 (rest lock).
        assertEquals(0f, predictedDisplacement(0.01f, 30L, 1f), 0.0001f)
        assertEquals(0f, predictedDisplacement(-0.014f, 30L, 1f), 0.0001f)
        // One-Euro beta units: Hz per norm/s. Suggested 0.04-0.15 is
        // pixel-space; in normalised space it would never open.
        assertEquals(1.9f, oneEuroEffectiveCutoffHz(1.9f, 3.4f, 0f), 0.01f)
        assertTrue(oneEuroEffectiveCutoffHz(1.9f, 3.4f, 1f) > 5f)
        assertTrue(oneEuroEffectiveCutoffHz(1.25f, 0.1f, 1f) < 1.4f)
    }

    @Test
    fun `yaw weight hysteresis 125ms no flicker sum one`() {
        val smoother = YawWeightSmoother()
        val out = FloatArray(SourceAngle.entries.size)
        val front = mapOf(SourceAngle.FRONT to 1f)
        val side = mapOf(SourceAngle.SIDE to 1f)
        smoother.update(front, 33L, out)
        assertEquals(1f, out[SourceAngle.FRONT.ordinal], 0.001f)
        // One frame at the other extreme must not pop.
        smoother.update(side, 33L, out)
        assertTrue("front still dominant: ${out[0]}", out[SourceAngle.FRONT.ordinal] > 0.6f)
        assertEquals(1f, out.sum(), 0.001f)
        // Sustained turn crosses over within ~250ms.
        repeat(8) { smoother.update(side, 33L, out) }
        assertTrue(out[SourceAngle.SIDE.ordinal] > 0.8f)
        assertEquals(1f, out.sum(), 0.001f)
        smoother.reset()
        smoother.update(side, 33L, out)
        assertEquals(1f, out[SourceAngle.SIDE.ordinal], 0.001f)
    }

    @Test
    fun `occlusion discrepancy no false fade hand fades`() {
        // Normal skin vs skin mean: exactly 1.
        assertEquals(1f, occlusionDiscrepancyAlpha(
            170f, 120f, 95f, 168f, 118f, 94f, 18f, 18f), 0.001f)
        // Lighting shift (brighter same hue): no false fade.
        assertTrue(occlusionDiscrepancyAlpha(
            195f, 145f, 118f, 168f, 118f, 94f, 20f, 18f) > 0.85f)
        // Dark object / hand shadow over cheek: fades to floor region.
        assertTrue(occlusionDiscrepancyAlpha(
            40f, 38f, 60f, 168f, 118f, 94f, 18f, 18f) <= 0.45f)
        // Texture spike alone (fingers/shadow edges): partial fade.
        val tex = occlusionDiscrepancyAlpha(
            170f, 120f, 95f, 168f, 118f, 94f, 55f, 18f)
        assertTrue("texture fade $tex", tex in 0.35f..0.75f)
        // Dilate: low cell spreads feathered alpha to neighbours.
        val grid = FloatArray(9) { 1f }; grid[4] = 0.35f
        val dilated = FloatArray(9)
        dilateAlphaGrid(grid, 3, 3, dilated)
        assertEquals(0.35f, dilated[4], 0.001f)
        assertTrue(dilated[0] < 1f && dilated[0] > 0.35f)
    }

    @Test
    fun `lab roundtrip reinhard lab bounded identity preserved`() {
        val lab = FloatArray(3); val rgb = FloatArray(3)
        srgbToLab(170f, 120f, 95f, lab)
        labToSrgb(lab[0], lab[1], lab[2], rgb)
        assertEquals(170f, rgb[0], 2f); assertEquals(120f, rgb[1], 2f)
        assertEquals(95f, rgb[2], 2f)
        // Same stats: identity transfer.
        val stats = ColourStats(170f, 120f, 95f, 30f, 26f, 22f)
        val out = FloatArray(6)
        reinhardLabTransfer(stats, stats, out)
        assertEquals(1f, out[0], 0.02f); assertEquals(0f, out[1], 3f)
        // Darker/cooler live skin: offsets negative-ish, scales clamped.
        val live = ColourStats(120f, 90f, 80f, 55f, 48f, 40f)
        reinhardLabTransfer(stats, live, out)
        for (i in listOf(0, 2, 4)) assertTrue(out[i] in 0.82f..1.22f)
        for (i in listOf(1, 3, 5)) assertTrue(out[i] in -38f..38f)
        // Skin sample filter excludes lips/eyes/brows, keeps cheeks.
        assertFalse(isSkinSampleLandmark(13))
        assertFalse(isSkinSampleLandmark(33))
        assertFalse(isSkinSampleLandmark(70))
        assertTrue(isSkinSampleLandmark(234))
        assertTrue(isSkinSampleLandmark(454))
        // Grain midtone weight.
        assertEquals(1f, grainMidtoneWeight(0.5f), 0.001f)
        assertEquals(0f, grainMidtoneWeight(0f), 0.001f)
        assertEquals(0f, grainMidtoneWeight(1f), 0.001f)
    }

    @Test
    fun `hair ml gate hysteresis scheduling never black box`() {
        assertEquals(1f, hairConfidenceAlpha(0.8f), 0.001f)
        assertEquals(0f, hairConfidenceAlpha(0.2f), 0.001f)
        assertEquals(0.5f, hairConfidenceAlpha(0.5f), 0.001f)
        assertTrue(hairMlMatteAccepted(0.20f, 0.01f, 0.0f, 0.85f, 0.4f))
        assertFalse(hairMlMatteAccepted(0.60f, 0.01f, 0.0f, 0.85f, 0.4f))
        assertFalse(hairMlMatteAccepted(0.20f, 0.40f, 0.0f, 0.85f, 0.4f))
        assertFalse(hairMlMatteAccepted(0.20f, 0.01f, 0.30f, 0.85f, 0.4f))
        assertFalse(hairMlMatteAccepted(0.20f, 0.01f, 0.0f, 0.40f, 0.4f))
        assertFalse(hairMlMatteAccepted(0.01f, 0.01f, 0.0f, 0.85f, 0.4f))
        assertTrue(segmenterShouldRun(0L, false))
        assertFalse(segmenterShouldRun(1L, false))
        assertFalse(segmenterShouldRun(3L, true)) // never vs landmarker
        assertEquals(781_618L, HAIR_MODEL_BYTES)
    }

    @Test
    fun `flawless checklist blink teeth hairline degradation thermal`() {
        val corr = FloatArray(2)
        blinkSymmetryCorrection(0.9f, 0.85f, corr) // delta 0.05 <= 0.08
        assertEquals(0f, corr[0], 0.001f); assertEquals(0f, corr[1], 0.001f)
        blinkSymmetryCorrection(0.4f, 0.95f, corr) // left lagging
        assertTrue(corr[0] in 0.1f..0.35f); assertEquals(0f, corr[1], 0.001f)
        blinkSymmetryCorrection(0.95f, 0.4f, corr)
        assertTrue(corr[1] in 0.1f..0.35f); assertEquals(0f, corr[0], 0.001f)
        assertTrue(blinkSmoothingAlpha(true, 33L) > blinkSmoothingAlpha(false, 33L))
        // Teeth/fill warm ivory saturation guard + tongue depth.
        val fill = mouthFillColour(210f, 190f, 170f)
        assertTrue(colourSaturation(fill[0], fill[1], fill[2]) <= 0.55f)
        assertEquals(0f, tongueDepthAlpha(0.2f), 0.001f) // no closed-lip bleed
        assertTrue(tongueDepthAlpha(0.6f) > 0.2f)
        // Hairline AO + fringe clamp.
        assertTrue(hairlineAoWidthPx(600f) in 6f..12f)
        assertTrue(hairlineAoAlpha() in 0.08f..0.18f)
        assertEquals(0.85f, fringeAlpha(1f), 0.001f)
        assertTrue(fringeAlpha(0.5f) <= 0.85f)
        // Expression gain: mouth free, brow/nose identity damped.
        assertEquals(1f, expressionPredictionGain(13), 0.001f)
        assertEquals(0.5f, expressionPredictionGain(70), 0.001f)
        assertEquals(0.5f, expressionPredictionGain(1), 0.001f)
        // Degradation tiers.
        assertEquals(0, degradationTier(0.2f, 120f, 0.3f))
        assertEquals(1, degradationTier(0.95f, 120f, 0.3f))
        assertEquals(2, degradationTier(0.95f, 30f, 0.3f))
        assertEquals(3.coerceAtMost(2), degradationTier(0.95f, 30f, 2f))
        // Thermal ladder + perf budget.
        assertEquals(0, thermalQualityLevel(0.5f, 0))
        assertEquals(1, thermalQualityLevel(0.9f, 0))
        assertEquals(1, thermalQualityLevel(1.1f, 0))
        assertEquals(2, thermalQualityLevel(1.1f, 1))
        assertEquals(2, thermalQualityLevel(1.5f, 2))
        assertTrue(perfWithinBudget(26f)); assertFalse(perfWithinBudget(30f))
        // Voice-lip sync: DSP ~43ms, compensation 50ms => -7ms.
        assertTrue(lipSyncWithinTolerance(lipSyncOffsetMs(43f, 50f)))
        assertFalse(lipSyncWithinTolerance(lipSyncOffsetMs(120f, 50f)))
        // Recording bitrate bands.
        assertTrue(recordingBitrateBps(720, 960) in 6_000_000..8_500_000)
        assertTrue(recordingBitrateBps(1080, 1440) in 12_000_000..18_000_000)
        assertTrue(recordingBitrateBps(720, 1280) in 6_000_000..14_000_000)
    }
}
