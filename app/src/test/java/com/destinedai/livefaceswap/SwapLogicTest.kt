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
            assertTrue(rect[2] > 0.3f && rect[3] > 0.3f)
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
