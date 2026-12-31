package com.destinedai.livefaceswap

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.view.View
import androidx.test.core.app.ActivityScenario
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/**
 * Activity-level tests on the JVM. The build sandbox has no KVM, so an
 * emulator cannot boot there; these exercise the real activity, layout and
 * overlay code paths (launch, controls, mesh snapshot for recording,
 * face-lost fade) instead. Real camera/encoder behaviour still needs a
 * physical device.
 */
@RunWith(RobolectricTestRunner::class)
// Legacy graphics: Robolectric's native Skia segfaults inside
// drawVertices' tri-colour shader on this host; the overlay logic
// under test (snapshot publication) does not need real rasterisation.
@Config(sdk = [34])
@GraphicsMode(GraphicsMode.Mode.LEGACY)
class MainActivityRobolectricTest {

    @Test
    fun `activity launches with camera chrome controls`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val shutter = activity.findViewById<View>(R.id.shutterButton)
                assertNotNull(shutter)
                assertTrue(
                    shutter.contentDescription.toString().contains("Record video")
                )
                assertNotNull(activity.findViewById<View>(R.id.faceButton))
                assertNotNull(activity.findViewById<View>(R.id.flipButton))
                assertNotNull(activity.findViewById<View>(R.id.settingsButton))
                assertNotNull(activity.findViewById<View>(R.id.swapToggleButton))
                // First run: the add-a-face hint is showing.
                assertEquals(
                    View.VISIBLE,
                    activity.findViewById<View>(R.id.faceHint).visibility
                )
                assertEquals(
                    View.GONE,
                    activity.findViewById<View>(R.id.recordingTimer).visibility
                )
                // Photo mode retargets the shutter to capture.
                activity.findViewById<View>(R.id.modePhoto).performClick()
                assertTrue(
                    shutter.contentDescription.toString().contains("Capture")
                )
                // Settings sheet opens with the voice changer inside.
                activity.findViewById<View>(R.id.settingsButton).performClick()
                assertEquals(
                    View.VISIBLE,
                    activity.findViewById<View>(R.id.settingsOverlay).visibility
                )
                assertNotNull(activity.findViewById<View>(R.id.voiceSwitch))
                assertNotNull(activity.findViewById<View>(R.id.recordVoiceButton))
            }
        }
    }

    @Test
    fun `record tap without camera does not crash or start recording`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                // No camera permission in the test environment: tapping
                // record must be a graceful no-op, never a crash.
                activity.findViewById<View>(R.id.shutterButton).performClick()
                assertEquals(
                    View.GONE,
                    activity.findViewById<View>(R.id.recordingTimer).visibility
                )
            }
        }
    }

    @Test
    fun `overlay publishes a mesh snapshot for recording and clears it when face is lost`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val overlay = activity.findViewById<FaceSwapOverlayView>(R.id.overlayView)
                overlay.measure(
                    View.MeasureSpec.makeMeasureSpec(720, View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(1280, View.MeasureSpec.EXACTLY)
                )
                overlay.layout(0, 0, 720, 1280)

                val source = Bitmap.createBitmap(480, 480, Bitmap.Config.ARGB_8888)
                Canvas(source).drawColor(Color.rgb(232, 184, 150))
                val landmarks = FloatArray(FaceMesh.VERTEX_COUNT * 2)
                for (i in 0 until FaceMesh.VERTEX_COUNT) {
                    val angle = i * 2.399963
                    val r = 0.30f * kotlin.math.sqrt(
                        (i + 1).toFloat() / FaceMesh.VERTEX_COUNT
                    )
                    landmarks[i * 2] = 0.5f + r * 0.78f * kotlin.math.cos(angle).toFloat()
                    landmarks[i * 2 + 1] = 0.5f + r * 1.05f * kotlin.math.sin(angle).toFloat()
                }
                // Pose estimation reads nose vs cheeks: place them frontally.
                landmarks[234 * 2] = 0.20f; landmarks[234 * 2 + 1] = 0.50f
                landmarks[454 * 2] = 0.80f; landmarks[454 * 2 + 1] = 0.50f
                landmarks[1 * 2] = 0.50f; landmarks[1 * 2 + 1] = 0.50f
                overlay.setSource(source, landmarks, Color.rgb(232, 184, 150))
                overlay.updateTarget(landmarks, 480, 640)
                val canvas = Canvas(
                    Bitmap.createBitmap(720, 1280, Bitmap.Config.ARGB_8888)
                )
                // View.draw() may skip onDraw for an unattached view under
                // Robolectric; invoke the real onDraw directly.
                val onDraw = FaceSwapOverlayView::class.java
                    .getDeclaredMethod("onDraw", Canvas::class.java)
                onDraw.isAccessible = true
                onDraw.invoke(overlay, canvas)

                val snapshot = overlay.meshSnapshot()
                assertNotNull("recorder needs a mesh snapshot", snapshot)
                assertTrue(snapshot!!.indices.isNotEmpty())
                assertTrue(snapshot.alphas.max() > 0.4f)

                // Face leaves the frame: after the fade, no mesh may remain
                // (no frozen mask over the background).
                repeat(30) {
                    // Robolectric's clock does not follow Thread.sleep.
                    org.robolectric.shadows.ShadowSystemClock.advanceBy(
                        java.time.Duration.ofMillis(16)
                    )
                    overlay.updateTarget(null, 0, 0)
                    onDraw.invoke(overlay, canvas)
                }
                assertNull(overlay.meshSnapshot())
            }
        }
    }
}
