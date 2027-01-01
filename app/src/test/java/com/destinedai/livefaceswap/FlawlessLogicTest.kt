package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class FlawlessLogicTest {
    @Test fun trackHoldNeverVanishesOnExtremeTurn() {
        val hold = TrackHoldTracker()
        hold.onSeen(0L, 60f, 0f)
        assertEquals(1f, hold.advance(200L), 0.001f) // inside 250ms hold
        assertEquals(1f, hold.advance(250L), 0.001f)
        val mid = hold.advance(325L)
        assertTrue(mid in 0.4f..0.6f) // decay 4-6 frames
        assertEquals(0f, hold.advance(500L), 0.001f)
        hold.onSeen(600L, 70f, 0f)
        assertEquals(1f, hold.alpha, 0.001f) // reacquire instant
    }

    @Test fun poseAlphaFloorNeverGone() {
        assertEquals(1f, poseAlphaPersistent(0.5f, 0f), 0.001f)
        assertTrue(poseAlphaPersistent(1f, 1f) >= 0.92f)
        assertTrue(confidenceFeatherScale(0f) > confidenceFeatherScale(1f))
    }

    @Test fun handSmootherFastAttackSlowRelease() {
        val smoother = OcclusionGridSmoother(2)
        val out = FloatArray(2)
        smoother.update(floatArrayOf(1f, 1f), out)
        smoother.update(floatArrayOf(0.35f, 1f), out)
        assertTrue(out[0] < 0.6f) // hand wins immediately
        smoother.update(floatArrayOf(1f, 1f), out)
        assertTrue(out[0] < 0.85f) // release glides, no pop
        assertEquals(0f, handContactShadowAlpha(1f), 0.001f)
        assertTrue(handContactShadowAlpha(0.65f) > 0.1f)
        assertTrue(handDilatePx(200f) in 4f..8f)
    }

    @Test fun colourTransferLockRoundtrips() {
        for (v in listOf(0f, 0.1f, 0.5f, 0.9f, 1f)) {
            assertEquals(v, linearToSrgb(srgbToLinear(v)), 0.002f)
            assertEquals(v, bt709Decode(bt709Encode(v)), 0.002f)
        }
    }

    @Test fun deltaE2000KnownAndTransferImproves() {
        val labA = FloatArray(3); val labB = FloatArray(3)
        srgbToLab(180f, 130f, 100f, labA)
        srgbToLab(180f, 130f, 100f, labB)
        assertEquals(0f, deltaE2000(labA, labB), 0.01f)
        // Source skin vs live skin: V149 transfer lands closer than V148.
        val source = ColourStats(200f, 160f, 130f, 30f, 28f, 25f)
        val live = ColourStats(150f, 105f, 80f, 26f, 24f, 22f)
        val out148 = FloatArray(6); val out149 = FloatArray(6)
        reinhardLabTransfer(source, live, out148)
        reinhardLabTransferV149(source, live, out149)
        fun transferred(out: FloatArray): FloatArray {
            val lab = FloatArray(3)
            srgbToLab(
                source.meanR * out[0] + out[1],
                source.meanG * out[2] + out[3],
                source.meanB * out[4] + out[5], lab
            )
            return lab
        }
        val liveLab = FloatArray(3)
        srgbToLab(live.meanR, live.meanG, live.meanB, liveLab)
        val d148 = deltaE2000(transferred(out148), liveLab)
        val d149 = deltaE2000(transferred(out149), liveLab)
        assertTrue("d149=$d149 d148=$d148", d149 < d148)
        assertTrue("d149=$d149", d149 < 11f) // mean-transfer proxy, seam target phone
    }

    @Test fun hairSoftAndEma() {
        assertEquals(0f, hairSoftAlpha(0.2f), 0.001f)
        assertTrue(hairSoftAlpha(0.9f) in 0.8f..0.85f)
        val ema = HairAlphaEma()
        ema.update(1f)
        val v = ema.update(0f)
        assertTrue(v in 0.5f..0.65f) // EMA 0.42, no chatter
        assertTrue(hairlineAoAlphaModulated(0f) >= 0.08f)
        assertTrue(hairlineAoAlphaModulated(1f) <= 0.18f)
    }

    @Test fun mouthDynamics() {
        assertTrue(mouthFeatherPx(400f) in 1.5f..3f)
        assertTrue(cavityLuminanceGain(100f, 80f) in 0.75f..1.3f)
        assertTrue(lipCornerScale(1f, 0f, 0f) > 1f)
        assertTrue(lipCornerScale(0f, 1f, 0f) < 1f)
    }

    @Test fun skinHighPassInteriorOnly() {
        assertTrue(highPassWeight(0.3f, 2f) in 0.15f..0.35f)
        assertEquals(0f, highPassWeight(0.98f, 2f), 0.001f)
        assertTrue(dogCentreWeight(2f) in 0.5f..0.8f)
    }

    @Test fun rimSpecularShadowNeck() {
        assertTrue(rimShade(0.9f, 0f, 0.3f) > 1f)
        assertTrue(specularCap(255f) < 255f)
        assertEquals(200f, specularCap(200f), 0.001f)
        assertTrue(shadowShade(1f, 0.3f) < 1f)
        assertTrue(neckShade(1f, 1f, 0f) < 1f)
        assertEquals(1f, neckShade(-1f, 1f, 0f), 0.01f)
    }

    @Test fun eyesCatchlightAndBlinkTiming() {
        assertEquals(0.75f, eyeInteriorAlpha(0f), 0.001f)
        assertEquals(1f, eyeInteriorAlpha(1f), 0.001f)
        assertTrue(blinkTimingAlpha(true, 33L) > blinkTimingAlpha(false, 33L))
    }

    @Test fun motionBlurAndPtsGuard() {
        assertTrue(motionBlurFeatherScale(2f) > 1.3f)
        assertEquals(1f, motionBlurFeatherScale(0f), 0.001f)
        assertTrue(motionBlurAlphaScale(2f) >= 0.88f)
        assertEquals(1001L, guardedPtsUs(500L, 1000L))
        assertEquals(101_000L, guardedPtsUs(999_999L, 1000L))
        assertEquals(33_000L, guardedPtsUs(33_000L, 0L))
        assertTrue(abs(cadenceJitterMs(40f, 33f) - 7f) < 0.01f)
    }
}
