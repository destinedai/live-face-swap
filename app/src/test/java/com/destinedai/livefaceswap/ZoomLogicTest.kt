package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Zoom clamping/mapping + adaptive quality: pure logic, no device needed. */
class ZoomLogicTest {

    @Test
    fun zoomClampsToRealCameraRange() {
        // Front camera caps at 4x, back at 10x: never fake beyond either.
        assertEquals(4f, ZoomLogic.clampZoom(8f, 1f, 4f), 0.001f)
        assertEquals(8f, ZoomLogic.clampZoom(8f, 1f, 10f), 0.001f)
        assertEquals(1f, ZoomLogic.clampZoom(0.5f, 1f, 4f), 0.001f)
        assertEquals(0.6f, ZoomLogic.clampZoom(0.6f, 0.6f, 8f), 0.001f)
        assertEquals(1f, ZoomLogic.clampZoom(Float.NaN, 1f, 4f), 0.001f)
    }

    @Test
    fun pinchMultipliesAndClamps() {
        assertEquals(2f, ZoomLogic.pinchZoom(1f, 2f, 1f, 10f), 0.001f)
        assertEquals(4f, ZoomLogic.pinchZoom(3f, 2f, 1f, 4f), 0.001f)
        assertEquals(1f, ZoomLogic.pinchZoom(2f, 0.25f, 1f, 10f), 0.001f)
        assertEquals(2f, ZoomLogic.pinchZoom(2f, Float.NaN, 1f, 10f), 0.001f)
    }

    @Test
    fun doubleTapTogglesOneToTwo() {
        assertEquals(2f, ZoomLogic.doubleTapTarget(1f, 1f, 10f), 0.001f)
        assertEquals(1f, ZoomLogic.doubleTapTarget(2f, 1f, 10f), 0.001f)
        assertEquals(1f, ZoomLogic.doubleTapTarget(5f, 1f, 10f), 0.001f)
        // Camera max below 2x: toggle to the real max, never beyond.
        assertEquals(1.5f, ZoomLogic.doubleTapTarget(1f, 1f, 1.5f), 0.001f)
        // No zoom range at all: stays put.
        assertEquals(1f, ZoomLogic.doubleTapTarget(1f, 1f, 1f), 0.001f)
    }

    @Test
    fun sliderMappingRoundTrips() {
        for (ratio in listOf(1f, 1.5f, 2f, 4f, 10f)) {
            val pos = ZoomLogic.zoomToSlider(ratio, 1f, 10f)
            assertEquals(ratio, ZoomLogic.sliderToZoom(pos, 1f, 10f), 0.01f)
        }
        assertEquals(1f, ZoomLogic.sliderToZoom(0f, 1f, 10f), 0.001f)
        assertEquals(10f, ZoomLogic.sliderToZoom(1f, 1f, 10f), 0.01f)
    }

    @Test
    fun zoomCropIsCentredAndExact() {
        val crop = ZoomLogic.zoomCropRect(1920, 1440, 2f)
        assertEquals(480, crop[0])
        assertEquals(360, crop[1])
        assertEquals(960, crop[2])
        assertEquals(720, crop[3])
        val full = ZoomLogic.zoomCropRect(1920, 1440, 1f)
        assertEquals(0, full[0])
        assertEquals(1920, full[2])
    }

    @Test
    fun pointMappingIntoZoomKeepsCentreAndEdges() {
        val centre = ZoomLogic.mapPointIntoZoom(0.5f, 0.5f, 3f)
        assertEquals(0.5f, centre[0], 0.001f)
        assertEquals(0.5f, centre[1], 0.001f)
        // Crop left edge (0.5 - 0.5/2 = 0.25 at 2x) maps to 0.
        val edge = ZoomLogic.mapPointIntoZoom(0.25f, 0.75f, 2f)
        assertEquals(0f, edge[0], 0.001f)
        assertEquals(1f, edge[1], 0.001f)
    }

    @Test
    fun adaptiveQualityStepsDownOverBudgetAndBackUpWithHeadroom() {
        val controller = AdaptiveQualityController()
        assertEquals(1f, controller.scale, 0.001f)
        // Sustained over-budget EMA steps down after the streak.
        assertFalse(controller.onInferenceEma(50f, 0L))
        assertFalse(controller.onInferenceEma(50f, 100L))
        assertTrue(controller.onInferenceEma(50f, 200L))
        assertEquals(0.75f, controller.scale, 0.001f)
        // Cooldown blocks immediate oscillation.
        assertFalse(controller.onInferenceEma(50f, 300L))
        // After cooldown, still over budget: step down again.
        controller.onInferenceEma(50f, 2_300L)
        controller.onInferenceEma(50f, 2_400L)
        assertTrue(controller.onInferenceEma(50f, 2_500L))
        assertEquals(0.5f, controller.scale, 0.001f)
        // Sustained headroom steps back up, one level at a time.
        var changed = false
        for (i in 0 until 10) {
            changed = controller.onInferenceEma(10f, 5_000L + i * 100L)
        }
        assertTrue(changed)
        assertEquals(0.75f, controller.scale, 0.001f)
    }

    @Test
    fun adaptiveQualityIgnoresInBudgetSamples() {
        val controller = AdaptiveQualityController()
        repeat(20) { i ->
            assertFalse(controller.onInferenceEma(24f, i * 500L))
        }
        assertEquals(1f, controller.scale, 0.001f)
        assertFalse(controller.onInferenceEma(Float.NaN, 20_000L))
    }
}
