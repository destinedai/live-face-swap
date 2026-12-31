package com.destinedai.livefaceswap

import android.view.View
import androidx.test.core.app.ActivityScenario
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import kotlin.math.cos
import kotlin.math.sin

/**
 * Latency budget guards for the "instant sync" requirement:
 *  - blend-in is visible on the first frame and complete within ~4 frames
 *    at 30 fps, and
 *  - feeding a tracked frame into the overlay (smoothing + pose estimate)
 *    costs far less than one frame interval, so it can never be the
 *    bottleneck in motion-to-overlay latency.
 *
 * These run on the JVM; real inference/camera latency is logged on-device
 * (logcat tags FaceLandmarkerHelper / MainActivity) for her device test.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
@GraphicsMode(GraphicsMode.Mode.LEGACY)
class LatencyBudgetTest {

    @Test
    fun `blend in visible first frame and complete within four frames`() {
        val tracker = FacePresenceTracker()
        tracker.onFaceSeen(0L)
        assertTrue(
            "visible immediately",
            tracker.alpha >= FacePresenceTracker.BLEND_IN_FLOOR
        )
        tracker.advance(33L) // frame 2 at 30 fps
        assertTrue("mostly in by frame 2: ${tracker.alpha}", tracker.alpha > 0.8f)
        tracker.advance(99L) // frame 4
        assertEquals("fully in by frame 4", 1f, tracker.alpha, 0.001f)
    }

    @Test
    fun `overlay frame update is far below one frame interval`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val overlay = activity.findViewById<FaceSwapOverlayView>(R.id.overlayView)
                overlay.measure(
                    View.MeasureSpec.makeMeasureSpec(720, View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(960, View.MeasureSpec.EXACTLY)
                )
                overlay.layout(0, 0, 720, 960)

                // Deterministic pseudo-face: points on nested ellipses.
                fun landmarks(shift: Float): FloatArray {
                    val flat = FloatArray(FaceMesh.VERTEX_COUNT * 2)
                    for (i in 0 until FaceMesh.VERTEX_COUNT) {
                        val a = i * 2.39996 // golden angle spread
                        val r = 0.05f + 0.25f * ((i % 97) / 97f)
                        flat[i * 2] = 0.5f + shift + r * cos(a).toFloat()
                        flat[i * 2 + 1] = 0.5f + r * 1.25f * sin(a).toFloat()
                    }
                    // Pose estimate reads cheeks + nose; pin them frontal.
                    flat[234 * 2] = 0.20f; flat[234 * 2 + 1] = 0.50f
                    flat[454 * 2] = 0.80f; flat[454 * 2 + 1] = 0.50f
                    flat[1 * 2] = 0.50f; flat[1 * 2 + 1] = 0.57f
                    return flat
                }

                // Warm the JIT, then measure steady-state frame updates.
                repeat(100) { overlay.updateTarget(landmarks(it * 0.0001f), 480, 640) }
                val frames = 600
                val started = System.nanoTime()
                repeat(frames) { overlay.updateTarget(landmarks(it * 0.0001f), 480, 640) }
                val avgMs = (System.nanoTime() - started) / 1_000_000.0 / frames
                println("Overlay updateTarget avg: $avgMs ms/frame over $frames frames")
                assertTrue(
                    "overlay update ${avgMs}ms must stay well under 33ms frame",
                    avgMs < 5.0
                )
            }
        }
    }
}
