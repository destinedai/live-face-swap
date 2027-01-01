package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class SwapLogicTest {

    @Test
    fun `mirrored front camera mesh is not culled wholesale`() {
        // Source triangle and its mirror image (front-camera landmarks).
        val source = signedTriangleArea(0.2f, 0.2f, 0.8f, 0.2f, 0.5f, 0.8f)
        val mirrored = signedTriangleArea(0.8f, 0.2f, 0.2f, 0.2f, 0.5f, 0.8f)
        assertTrue(source * mirrored < 0f)
        // Old rule (area * sourceArea <= 0) culled every front-camera
        // triangle. With the frame-level flip recognised, it draws.
        assertTrue(triangleShouldDraw(source, mirrored, globalFlip = true))
        assertFalse(triangleShouldDraw(source, mirrored, globalFlip = false))
        // A genuinely folded triangle in a mirrored frame is still culled.
        assertFalse(triangleShouldDraw(source, source, globalFlip = true))
        // Degenerate triangles never draw.
        assertFalse(triangleShouldDraw(source, 0f, globalFlip = true))
        assertFalse(triangleShouldDraw(0f, mirrored, globalFlip = true))
        // Near-degenerate (noise-flipping) triangles never draw either.
        assertFalse(triangleShouldDraw(source, 0.1f, globalFlip = false))
        assertFalse(triangleShouldDraw(0.1f, mirrored, globalFlip = true))
    }

    @Test
    fun `mesh orientation detects global mirror`() {
        val source = floatArrayOf(10f, -4f, 6f)
        val mirrored = floatArrayOf(-10f, 4f, -6f)
        val same = floatArrayOf(9f, -3f, 5f)
        assertTrue(meshOrientationFlipped(source, mirrored))
        assertFalse(meshOrientationFlipped(source, same))
        assertFalse(meshOrientationFlipped(floatArrayOf(0f), floatArrayOf(1f)))
    }

    @Test
    fun `smoothing time constant is frame rate independent`() {
        val at30 = smoothingAlpha(0.45f, 33L)
        val at60 = smoothingAlpha(0.45f, 16L)
        val at15 = smoothingAlpha(0.45f, 66L)
        assertTrue(abs(at30 - 0.45f) < 0.03f)
        // Two 60fps steps ≈ one 30fps step; one 15fps step ≈ two 30fps.
        val twoAt60 = 1f - (1f - at60) * (1f - at60)
        assertTrue(abs(twoAt60 - at30) < 0.03f)
        val twoAt30 = 1f - (1f - at30) * (1f - at30)
        assertTrue(abs(at15 - twoAt30) < 0.04f)
    }

    @Test
    fun `photo variant points map back to original`() {
        fun check(variant: PhotoVariant, vx: Float, vy: Float, ox: Float, oy: Float) {
            val mapped = photoVariantToOriginal(variant, vx, vy)
            assertEquals(ox.toDouble(), mapped[0].toDouble(), 1e-5)
            assertEquals(oy.toDouble(), mapped[1].toDouble(), 1e-5)
        }
        check(PhotoVariant.ORIGINAL, 0.3f, 0.7f, 0.3f, 0.7f)
        check(PhotoVariant.MIRROR_X, 0.3f, 0.7f, 0.7f, 0.7f)
        check(PhotoVariant.ROTATE_180, 0.3f, 0.7f, 0.7f, 0.3f)
        // Rotating (0.2,0.9) 90 CW gives (0.1,0.2); inverse must return it.
        check(PhotoVariant.ROTATE_90_CW, 0.1f, 0.2f, 0.2f, 0.9f)
        // Rotating (0.2,0.9) 270 CW gives (0.9,0.8); inverse must return it.
        check(PhotoVariant.ROTATE_270_CW, 0.9f, 0.8f, 0.2f, 0.9f)
        // Centre of a centre crop is the centre of the photo.
        check(PhotoVariant.CENTER_CROP_50, 0.5f, 0.5f, 0.5f, 0.5f)
        check(PhotoVariant.CENTER_CROP_50, 0f, 0f, 0.25f, 0.25f)
        check(PhotoVariant.CENTER_CROP_70, 1f, 1f, 0.85f, 0.85f)
        // Every variant is attempted, original first.
        assertEquals(PhotoVariant.ORIGINAL, PHOTO_VARIANT_ORDER.first())
        assertEquals(PhotoVariant.values().size, PHOTO_VARIANT_ORDER.toSet().size)
    }

    @Test
    fun `fallback texture coords map template into face rect`() {
        // Template spanning x 0.3..0.7, y 0.2..0.8.
        val template = floatArrayOf(0.3f, 0.2f, 0.7f, 0.8f, 0.5f, 0.5f)
        val uv = fallbackTextureCoords(template, 0.15f, 0.08f, 0.70f, 0.84f)
        assertEquals(0.15, uv[0].toDouble(), 1e-5)
        assertEquals(0.08, uv[1].toDouble(), 1e-5)
        assertEquals(0.85, uv[2].toDouble(), 1e-5)
        assertEquals(0.92, uv[3].toDouble(), 1e-5)
        assertEquals(0.50, uv[4].toDouble(), 1e-5)
        assertEquals(0.50, uv[5].toDouble(), 1e-5)
        // Rect always stays inside the photo for common aspects.
        for ((w, h) in listOf(1080 to 1920, 1920 to 1080, 1000 to 1000, 480 to 640)) {
            val rect = fallbackFaceRect(w, h)
            assertTrue(rect[0] >= 0f && rect[1] >= 0f)
            assertTrue(rect[0] + rect[2] <= 1.001f)
            assertTrue(rect[1] + rect[3] <= 1.001f)
            assertTrue(rect[2] > 0.25f && rect[3] > 0.25f)
            // Chin UVs stay off clothing: rect bottom bounded.
            assertTrue(rect[1] + rect[3] <= 0.82f)
        }
    }

    @Test
    fun `audio pts come from sample clock and never go backwards`() {
        val first = audioChunkPtsUs(10_000, 10_000, 48_000, 50_000, -1, 512)
        assertEquals(0L, first)
        val second = audioChunkPtsUs(10_512, 10_000, 48_000, 50_000, first, 512)
        // 512 samples at 48kHz = 10666us; latency comp already absorbed by
        // the clamp at zero, so spacing grows honestly from there.
        assertTrue(second > first)
        val later = audioChunkPtsUs(58_000, 10_000, 48_000, 50_000, second, 512)
        assertEquals(950_000L, later)
        // Out-of-order chunk still advances monotonically.
        val stale = audioChunkPtsUs(10_100, 10_000, 48_000, 50_000, later, 512)
        assertTrue(stale > later)
    }

    @Test
    fun `center crop rect matches fill center framing`() {
        // 3:4 frame into tall 9:19.5 preview: crop width, full height.
        val tall = centerCropRect(0.75f, 9f / 19.5f)
        assertEquals(1f, tall[3], 1e-5f)
        assertTrue(tall[2] < 0.62f && tall[2] > 0.61f)
        assertEquals((1f - tall[2]) / 2f, tall[0], 1e-5f)
        // Same aspect: no crop. Wider target: crop height.
        val same = centerCropRect(0.75f, 0.75f)
        assertEquals(1f, same[2], 1e-5f)
        assertEquals(1f, same[3], 1e-5f)
        val wide = centerCropRect(0.75f, 16f / 9f)
        assertEquals(1f, wide[2], 1e-5f)
        assertTrue(wide[3] < 0.43f)
    }

    @Test
    fun `mouth openness separates closed from open`() {
        val landmarks = FloatArray(468 * 2)
        landmarks[61 * 2] = 0.40f; landmarks[61 * 2 + 1] = 0.70f
        landmarks[291 * 2] = 0.60f; landmarks[291 * 2 + 1] = 0.70f
        landmarks[13 * 2] = 0.50f; landmarks[13 * 2 + 1] = 0.695f
        landmarks[14 * 2] = 0.50f; landmarks[14 * 2 + 1] = 0.705f
        assertTrue(mouthOpenness(landmarks, 480, 640) < 0.16f)
        landmarks[14 * 2 + 1] = 0.74f
        assertTrue(mouthOpenness(landmarks, 480, 640) > 0.16f)
        assertEquals(0f, mouthOpenness(FloatArray(10), 480, 640), 0f)
    }

    @Test
    fun `largest face wins by bbox area`() {
        val small = floatArrayOf(0.4f, 0.4f, 0.6f, 0.6f)
        val large = floatArrayOf(0.1f, 0.1f, 0.9f, 0.9f)
        assertTrue(landmarkBboxArea(large) > landmarkBboxArea(small))
        assertEquals(0f, landmarkBboxArea(FloatArray(0)), 0f)
    }
}

class StabilizationAndColourTest {

    @Test
    fun `culling v2 never removes a facial side at yaw`() {
        // Frontal mirrored: full survival both signs of source winding.
        for (src in floatArrayOf(120f, -120f, 8f, -8f)) {
            assertTrue(triangleShouldDrawV2(src, -src, globalFlip = true, expectedTargetArea = kotlin.math.abs(src)))
        }
        // Turning side compresses and small triangles flip: kept.
        assertTrue(triangleShouldDrawV2(-120f, 18f, globalFlip = true, expectedTargetArea = 120f))
        assertTrue(triangleShouldDrawV2(120f, -18f, globalFlip = true, expectedTargetArea = 120f))
        // Large fold: culled. Extreme stretch sliver: culled. Degenerate: culled.
        assertFalse(triangleShouldDrawV2(-120f, -100f, globalFlip = true, expectedTargetArea = 120f))
        assertFalse(triangleShouldDrawV2(-20f, 400f, globalFlip = true, expectedTargetArea = 20f))
        assertFalse(triangleShouldDrawV2(-120f, 0.01f, globalFlip = true, expectedTargetArea = 120f))
    }

    @Test
    fun `one euro filter kills rest jitter and tracks steps fast`() {
        val filter = OneEuroFilter()
        filter.reset(0.5f)
        var out = 0.5f
        // Alternating +-0.004 jitter at 30fps for 2 seconds.
        repeat(60) { i ->
            out = filter.filter(if (i % 2 == 0) 0.504f else 0.496f, 33L)
        }
        assertTrue("rest jitter attenuated: $out", kotlin.math.abs(out - 0.5f) < 0.0012f)
        // Step to 0.7: reaches 90% within ~250ms (no swimming lag).
        var frames = 0
        while (out < 0.68f && frames < 30) {
            out = filter.filter(0.7f, 33L)
            frames++
        }
        assertTrue("step tracked in $frames frames", frames <= 9)
    }

    @Test
    fun `stabilizer deadband holds still face perfectly still`() {
        val stabilizer = LandmarkStabilizer(4)
        val base = FloatArray(8) { 0.5f }
        val out = base.copyOf()
        stabilizer.reset(base, 4)
        val expr = BooleanArray(4)
        repeat(30) { i ->
            val noisy = FloatArray(8) { 0.5f + if ((it + i) % 2 == 0) 0.0004f else -0.0004f }
            stabilizer.stabilize(noisy, out, 4, 33L, expr)
        }
        for (v in out) assertTrue(kotlin.math.abs(v - 0.5f) < 0.0006f)
    }

    @Test
    fun `colour transfer matches live skin statistics`() {
        val source = ColourStats(190f, 150f, 120f, 30f, 26f, 22f)
        val live = ColourStats(120f, 88f, 66f, 24f, 20f, 17f)
        val t = colourTransfer(source, live, strength = 1f)
        // Applying scale/offset to source mean lands on live mean.
        assertEquals(live.meanR.toDouble(), (source.meanR * t[0] + t[1]).toDouble(), 1.5)
        assertEquals(live.meanG.toDouble(), (source.meanG * t[2] + t[3]).toDouble(), 1.5)
        assertEquals(live.meanB.toDouble(), (source.meanB * t[4] + t[5]).toDouble(), 1.5)
        // Scales stay sane (identity preserved, no blowout).
        for (i in intArrayOf(0, 2, 4)) assertTrue(t[i] in 0.55f..1.8f)
    }

    @Test
    fun `occlusion tracker fades on hand signature and recovers`() {
        val tracker = OcclusionTracker()
        fun face(cx: Float, cy: Float, w: Float): FloatArray {
            val lm = FloatArray(468 * 2)
            for (i in 0 until 468) {
                lm[i * 2] = cx + (i % 24 - 12) / 24f * w
                lm[i * 2 + 1] = cy + (i / 24 - 10) / 20f * w * 1.3f
            }
            return lm
        }
        // Clean tracking, gentle motion: no occlusion.
        repeat(10) { i ->
            assertFalse(tracker.onFrame(face(0.5f + i * 0.002f, 0.5f, 0.5f), 0.002f, 33L))
        }
        assertTrue(tracker.occlusionAlpha > 0.95f)
        // Hand covers face: bbox collapses + jitter spikes.
        var occluded = false
        repeat(14) {
            occluded = tracker.onFrame(face(0.52f, 0.52f, 0.28f), 0.04f, 33L) || occluded
        }
        assertTrue("hand signature occludes", occluded)
        assertTrue("alpha faded ${tracker.occlusionAlpha}", tracker.occlusionAlpha < 0.8f)
        // Hand removed: clean frames recover alpha toward 1.
        repeat(30) { tracker.onFrame(face(0.5f, 0.5f, 0.5f), 0.002f, 33L) }
        assertTrue("recovered ${tracker.occlusionAlpha}", tracker.occlusionAlpha > 0.9f)
    }

    @Test
    fun `hair sway lags head motion and settles`() {
        val sway = HairSway()
        // Head shakes right fast: hair offsets left (lag), bounded.
        repeat(10) { sway.update(headVelX = 1.2f, headVelY = 0f, headRollDeg = 0f, dtMs = 33L) }
        assertTrue("hair lags opposite motion: ${sway.offsetX}", sway.offsetX < -0.005f)
        assertTrue(kotlin.math.abs(sway.offsetX) < 0.09f)
        // Head stops: spring settles back near zero (not static offset).
        repeat(90) { sway.update(0f, 0f, 0f, 33L) }
        assertTrue("settled ${sway.offsetX}", kotlin.math.abs(sway.offsetX) < 0.004f)
        // Roll follows head roll with lag.
        repeat(20) { sway.update(0f, 0f, headRollDeg = 18f, dtMs = 33L) }
        assertTrue("roll follows ${sway.rollDeg}", sway.rollDeg > 6f)
    }

    @Test
    fun `feather interior opaque and gl texcoords upright`() {
        // Interior exactly opaque frontal (no ghost perimeter).
        for (r in floatArrayOf(0f, 0.5f, 0.85f, 0.93f)) {
            assertEquals(1f, featherAlpha(r, false, 0f), 0.001f)
        }
        // v1.4.6: oval + diagonal cheek vertices opaque; feather outside.
        assertEquals(1f, featherAlpha(0.5f, true, 0f), 0f)
        assertEquals(1f, featherAlpha(1f, true, 0f), 0f)
        assertEquals(1f, featherAlpha(0.99f, false, 0.5f), 0f)
        assertTrue(featherAlpha(1.08f, false, 0f) in 0.1f..0.9f)
        assertEquals(0f, featherAlpha(1.10f, false, 0f), 0f) // v1.4.7 tighter border
        // Recorder quad: bottom vertices sample larger v (lower rows).
        val q = glQuadTexCoords(floatArrayOf(0f, 0f, 1f, 1f))
        assertEquals(1f, q[1], 0.001f); assertEquals(0f, q[5], 0.001f)
        val tall = glQuadTexCoords(floatArrayOf(0.19f, 0f, 0.62f, 1f))
        assertTrue(tall[1] > tall[5])
        // Mesh UV identical to preview (forehead stays forehead).
        assertEquals(0.15f, glMeshTexCoord(0.5f, 0.15f)[1], 0.001f)
        assertEquals(0.70f, glMeshTexCoord(0.5f, 0.70f)[1], 0.001f)
    }

    @Test
    fun `hair gate rejects black box cases and accepts clean matte`() {
        val clean = HairMatteStats(8f, 120f, 0.25f, 0.02f, 0f, false, 0.45f)
        assertTrue(hairMatteAccepted(clean))
        // Dark bg + dark hair: separability too low -> OFF, never black box.
        assertFalse(hairMatteAccepted(clean.copy(separability = 20f)))
        // Rectangle matte: kept/border too high -> OFF.
        assertFalse(hairMatteAccepted(clean.copy(keptFraction = 0.9f)))
        assertFalse(hairMatteAccepted(clean.copy(borderAlpha = 0.6f)))
        // Corners disagree (hair in corner) -> OFF.
        assertFalse(hairMatteAccepted(clean.copy(cornerDistance = 90f)))
        // Matte over eyes -> OFF.
        assertFalse(hairMatteAccepted(clean.copy(eyeBandAlpha = 0.4f)))
        assertFalse(hairMatteAccepted(clean.copy(anchorClamped = true)))
        assertFalse(hairMatteAccepted(clean.copy(keptFraction = 0.01f)))
    }

    @Test
    fun `colour transfer bounded no washout`() {
        val t = colourTransfer(
            ColourStats(150f, 150f, 150f, 60f, 60f, 60f),
            ColourStats(170f, 170f, 170f, 25f, 25f, 25f)
        )
        for (i in intArrayOf(0, 2, 4)) assertTrue(t[i] in 0.82f..1.22f)
        for (i in intArrayOf(1, 3, 5)) assertTrue(kotlin.math.abs(t[i]) <= 38f)
        // Blacks not lifted into grey, whites not crushed.
        assertTrue(30f * t[0] + t[1] <= 55f)
        assertTrue(230f * t[0] + t[1] >= 200f)
    }

    @Test
    fun `v146 combined alpha frontal exactly one and coverage expands`() {
        // Frontal still: every multiplier 1 -> opaque, no fading/ghost.
        assertEquals(1f, combinedSwapAlpha(1f, poseAlphaForYaw(0f), 1f, 1f), 0f)
        assertEquals(1f, poseAlphaForYaw(0.5f), 0f)
        assertTrue(poseAlphaForYaw(1f) >= 0.92f)
        // Interior features undisplaced; oval pushed out for coverage.
        assertEquals(1f, coverageDisplacement(0.2f, 0f), 0.001f)
        assertTrue(coverageDisplacement(1f, 0f) in 1.02f..1.03f) // v1.4.7: was 1.055, floated
        assertTrue(borderExpansion(0f) > coverageDisplacement(1f, 0f))
        // Mouth: talking/closed never culls (no grey hole); wide open does.
        assertFalse(mouthInteriorShouldCull(0.16f))
        assertFalse(mouthInteriorShouldCull(0.30f))
        assertTrue(mouthInteriorShouldCull(0.40f))
    }

    @Test
    fun `v146 motion prediction cancels lag bounded`() {
        val count = 468
        val raw = FloatArray(count * 2) { 0.5f }
        val out = FloatArray(count * 2) { 0.5f }
        val stab = LandmarkStabilizer(count)
        val expr = BooleanArray(count)
        stab.reset(raw, count)
        // Face moves right steadily 0.01/frame.
        var x = 0.5f
        repeat(12) {
            x += 0.01f
            for (i in 0 until count) raw[i * 2] = x
            stab.stabilize(raw, out, count, 33L, expr)
        }
        val before = out[0]
        stab.predict(out, count, 50L)
        assertTrue("predicted ahead ${out[0]} > $before", out[0] > before + 0.002f)
        assertTrue(out[0] - before <= LandmarkStabilizer.MAX_PREDICT + 0.001f)
        // Rest: prediction does not shake a still face.
        val raw2 = FloatArray(count * 2) { 0.5f }
        val out2 = FloatArray(count * 2) { 0.5f }
        val stab2 = LandmarkStabilizer(count)
        stab2.reset(raw2, count)
        repeat(10) { stab2.stabilize(raw2, out2, count, 33L, expr) }
        stab2.predict(out2, count, 50L)
        assertEquals(0.5f, out2[0], 0.001f)
    }
}
