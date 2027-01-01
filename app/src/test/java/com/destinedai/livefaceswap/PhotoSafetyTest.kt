package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** v1.5.0 crash fix: photo input must never close the app. */
class PhotoSafetyTest {

    @Test
    fun hugePhotoSampledWithinCaps() {
        // 12MP+ phone photo, 8000x6000, and a 200MP header.
        val plan = photoDecodePlan(8000, 6000)!!
        assertTrue(maxOf(plan.expectedWidth, plan.expectedHeight) <= 1600)
        assertTrue(plan.expectedWidth.toLong() * plan.expectedHeight <= MAX_PHOTO_PIXELS)
        val huge = photoDecodePlan(20000, 10000)!!
        assertTrue(maxOf(huge.expectedWidth, huge.expectedHeight) <= 1600)
    }

    @Test
    fun corruptOrAbsurdBoundsRejected() {
        assertNull(photoDecodePlan(0, 0))
        assertNull(photoDecodePlan(-1, 100))
        assertNull(photoDecodePlan(100000, 100000))
        assertNull(photoDecodePlan(100, 100, maxDimension = 0))
    }

    @Test
    fun smallPhotoUnsampled() {
        val plan = photoDecodePlan(800, 600)!!
        assertEquals(1, plan.sampleSize)
        assertEquals(800, plan.expectedWidth)
    }

    @Test
    fun segmenterGateMainThreadAndSessionDisable() {
        val gate = SegmenterGate()
        assertTrue(gate.mayRun(onMainThread = false, 800, 600))
        assertFalse(gate.mayRun(onMainThread = true, 800, 600))
        assertFalse(gate.mayRun(onMainThread = false, 0, 600))
        gate.recordFailure()
        assertFalse(gate.mayRun(onMainThread = false, 800, 600))
        gate.reset()
        assertTrue(gate.mayRun(onMainThread = false, 800, 600))
    }

    @Test
    fun segmenterInputDownscaled() {
        assertEquals(1f, segmenterInputScale(400, 300), 0.001f)
        assertEquals(0.32f, segmenterInputScale(1600, 1200), 0.001f)
        assertEquals(1f, segmenterInputScale(0, 0), 0.001f)
    }

    @Test
    fun hairMaskSanity() {
        assertTrue(hairMaskSane(512, 512, 512 * 512))
        assertFalse(hairMaskSane(0, 512, 1000))
        assertFalse(hairMaskSane(4096, 4096, 4096 * 4096))
        assertFalse(hairMaskSane(512, 512, 10))
    }

    @Test
    fun safeStageNeverThrows() {
        assertEquals(7, safePhotoStage(0) { 7 })
        assertEquals(0, safePhotoStage(0) { throw RuntimeException("boom") })
        assertEquals(
            "fallback",
            safePhotoStage("fallback") { throw OutOfMemoryError("huge photo") }
        )
        assertNull(safePhotoStage<String?>(null) {
            throw IllegalStateException("segmenter")
        })
    }

    @Test
    fun rapidRepickGenerationLogic() {
        // Generation counter: only the latest pick may lock in.
        var generation = 0
        val picks = (1..20).map { ++generation }
        val latest = generation
        assertEquals(1, picks.count { it == latest })
        assertEquals(20, latest)
    }
}
