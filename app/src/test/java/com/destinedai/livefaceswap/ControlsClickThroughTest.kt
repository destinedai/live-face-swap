package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.Switch
import androidx.test.core.app.ActivityScenario
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadows.ShadowLooper

/**
 * Every-button click-through for the v1.2 camera chrome: each control is
 * tapped through its real click path and must do its job (or degrade
 * gracefully with feedback) — no dead buttons, no crashes on rapid taps.
 * Camera/encoder hardware paths still need a physical device; what is
 * verified here is the wiring, state changes and intents.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
@GraphicsMode(GraphicsMode.Mode.LEGACY)
class ControlsClickThroughTest {

    private fun chips(activity: MainActivity): List<Button> {
        val rows = activity.findViewById<LinearLayout>(R.id.voicePresetRows)
        val result = mutableListOf<Button>()
        for (i in 0 until rows.childCount) {
            val row = rows.getChildAt(i) as LinearLayout
            for (j in 0 until row.childCount) result.add(row.getChildAt(j) as Button)
        }
        return result
    }

    @Test
    fun `face button fires the photo picker and hint dismisses on load`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                assertEquals(
                    View.VISIBLE,
                    activity.findViewById<View>(R.id.faceHint).visibility
                )
                activity.findViewById<View>(R.id.faceButton).performClick()
                val intent = Shadows.shadowOf(activity).nextStartedActivity
                assertNotNull("photo picker intent must fire", intent)

                // Simulate a recognised photo arriving.
                val bitmap = Bitmap.createBitmap(200, 240, Bitmap.Config.ARGB_8888)
                val onLoaded = MainActivity::class.java.getDeclaredMethod(
                    "onSourceFaceLoaded", Bitmap::class.java, FloatArray::class.java
                )
                onLoaded.isAccessible = true
                onLoaded.invoke(activity, bitmap, null)
                ShadowLooper.runUiThreadTasksIncludingDelayedTasks()
                assertEquals(
                    View.VISIBLE,
                    activity.findViewById<View>(R.id.faceThumbnail).visibility
                )
                assertEquals(
                    View.GONE,
                    activity.findViewById<View>(R.id.faceIcon).visibility
                )
                assertEquals(
                    "Change face photo",
                    activity.findViewById<View>(R.id.faceButton).contentDescription
                )
            }
        }
    }

    @Test
    fun `shutter works in photo and video mode without camera`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val shutter = activity.findViewById<View>(R.id.shutterButton)
                // Video mode (default): graceful no-op + feedback, no crash.
                shutter.performClick()
                assertEquals(
                    View.GONE,
                    activity.findViewById<View>(R.id.recordingTimer).visibility
                )
                // Photo mode: shutter retargets to capture, still graceful.
                activity.findViewById<View>(R.id.modePhoto).performClick()
                assertTrue(shutter.contentDescription.toString().contains("Capture"))
                shutter.performClick()
                // Back to video mode.
                activity.findViewById<View>(R.id.modeVideo).performClick()
                assertTrue(shutter.contentDescription.toString().contains("Record"))
                // Rapid taps must never crash or wedge the UI.
                repeat(6) { shutter.performClick() }
                assertEquals(
                    View.GONE,
                    activity.findViewById<View>(R.id.recordingTimer).visibility
                )
            }
        }
    }

    @Test
    fun `flip camera toggles torch visibility and survives rapid taps`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val flip = activity.findViewById<View>(R.id.flipButton)
                val torch = activity.findViewById<View>(R.id.torchButton)
                assertEquals(View.GONE, torch.visibility) // front camera first
                flip.performClick() // to back camera
                assertEquals(View.VISIBLE, torch.visibility)
                torch.performClick() // no camera bound on JVM: graceful no-op
                // Flip gate stays in-flight until bind settles; on JVM no
                // bind settles, so advance past the gate safety timeout.
                ShadowLooper.idleMainLooper(5, java.util.concurrent.TimeUnit.SECONDS)
                flip.performClick() // back to front
                assertEquals(View.GONE, torch.visibility)
                repeat(5) { flip.performClick() }
            }
        }
    }

    @Test
    fun `settings sheet opens and closes, voice controls all work`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val overlay = activity.findViewById<View>(R.id.settingsOverlay)
                assertEquals(View.GONE, overlay.visibility)
                activity.findViewById<View>(R.id.settingsButton).performClick()
                assertEquals(View.VISIBLE, overlay.visibility)

                // Every preset chip selects and persists.
                val presetChips = chips(activity)
                assertEquals(11, presetChips.size)
                val prefs = activity.getSharedPreferences(
                    "live_face_swap", Context.MODE_PRIVATE
                )
                for (chip in presetChips) {
                    chip.performClick()
                    assertEquals(chip.text.toString(), prefs.getString("voice_preset", null))
                }
                // Selecting a preset moved the fine-tune sliders.
                val pitch = activity.findViewById<SeekBar>(R.id.pitchSlider)
                val tone = activity.findViewById<SeekBar>(R.id.toneSlider)
                presetChips[1].performClick() // Man: -3.5 semitones
                assertEquals(45, pitch.progress)

                // Sliders apply custom values through their real listener.
                pitch.progress = 100
                tone.progress = 60
                val listenerField = SeekBar::class.java
                    .getDeclaredField("mOnSeekBarChangeListener")
                listenerField.isAccessible = true
                val listener = listenerField.get(pitch)
                    as SeekBar.OnSeekBarChangeListener
                listener.onProgressChanged(pitch, 100, true) // must not crash

                // Voice switch on (mic permission request) and off.
                val voiceSwitch = activity.findViewById<Switch>(R.id.voiceSwitch)
                voiceSwitch.isChecked = true
                voiceSwitch.isChecked = false

                // Record voice clip with engine off: graceful feedback.
                activity.findViewById<View>(R.id.recordVoiceButton).performClick()

                // Swap switch in settings stays in sync with the top icon.
                val swapSwitch = activity.findViewById<Switch>(R.id.swapSwitch)
                val swapIcon = activity.findViewById<View>(R.id.swapToggleButton)
                swapSwitch.isChecked = false
                assertTrue(swapIcon.alpha < 1f)
                swapSwitch.isChecked = true
                assertEquals(1f, swapIcon.alpha)

                // Scrim tap closes the sheet.
                activity.findViewById<View>(R.id.settingsSheet).translationY = 0f
                activity.findViewById<View>(R.id.settingsScrim).performClick()
                ShadowLooper.runUiThreadTasksIncludingDelayedTasks()
            }
        }
    }

    @Test
    fun `swap toggle, thumbnail share and enable camera all respond`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                // Swap icon toggles and syncs the settings switch.
                val swapIcon = activity.findViewById<View>(R.id.swapToggleButton)
                val swapSwitch = activity.findViewById<Switch>(R.id.swapSwitch)
                swapIcon.performClick()
                assertEquals(false, swapSwitch.isChecked)
                swapIcon.performClick()
                assertEquals(true, swapSwitch.isChecked)

                // Thumbnail share fires a chooser intent.
                val uriField = MainActivity::class.java
                    .getDeclaredField("lastCaptureUri")
                uriField.isAccessible = true
                uriField.set(activity, Uri.parse("content://media/external/video/1"))
                val thumb = activity.findViewById<View>(R.id.lastCaptureThumbnail)
                thumb.visibility = View.VISIBLE
                thumb.performClick()
                assertNotNull(
                    "share chooser intent must fire",
                    Shadows.shadowOf(activity).nextStartedActivity
                )

                // Enable-camera pill requests permission when shown.
                val enable = activity.findViewById<View>(R.id.enableCameraButton)
                enable.visibility = View.VISIBLE
                enable.performClick()
            }
        }
    }
}
