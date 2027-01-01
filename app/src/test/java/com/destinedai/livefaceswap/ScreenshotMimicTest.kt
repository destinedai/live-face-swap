package com.destinedai.livefaceswap

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.graphics.drawable.BitmapDrawable
import android.view.View
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import java.io.File
import java.io.FileOutputStream
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/**
 * "Mimic emulator" screenshots: renders the real activity, layout and
 * drawables to PNGs on the JVM with Robolectric's native graphics, for
 * visual UI inspection when no emulator can boot (no KVM in the sandbox).
 *
 * The camera preview area is filled with a clearly-labelled synthetic
 * scene (there is no camera on the JVM), and status/recording states are
 * set to the values the real flows produce. These images prove the UI
 * renders cleanly; they do not prove real camera or tracking behaviour.
 *
 * Output directory: $SCREENSHOT_DIR, else build/screenshots.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], qualifiers = "w360dp-h800dp-xhdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class ScreenshotMimicTest {

    private fun outputDir(): File {
        val dir = System.getenv("SCREENSHOT_DIR")?.let { File(it) }
            ?: File("build/screenshots")
        dir.mkdirs()
        return dir
    }

    /** Synthetic stand-in for the camera feed, labelled as such. */
    private fun syntheticScene(activity: MainActivity): BitmapDrawable {
        val bmp = Bitmap.createBitmap(720, 1600, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        paint.shader = LinearGradient(
            0f, 0f, 0f, 1600f,
            Color.rgb(38, 52, 64), Color.rgb(16, 22, 28),
            Shader.TileMode.CLAMP
        )
        canvas.drawRect(0f, 0f, 720f, 1600f, paint)
        paint.shader = null
        // Simple synthetic "person" silhouette so controls sit over a scene.
        paint.color = Color.rgb(198, 152, 118)
        canvas.drawOval(235f, 300f, 485f, 640f, paint) // face
        paint.color = Color.rgb(30, 26, 24)
        canvas.drawOval(235f, 270f, 485f, 430f, paint) // hair
        paint.color = Color.rgb(198, 152, 118)
        canvas.drawOval(255f, 360f, 465f, 640f, paint)
        paint.color = Color.rgb(52, 84, 110)
        canvas.drawRoundRect(150f, 680f, 570f, 1600f, 90f, 90f, paint) // shoulders/top
        paint.color = Color.argb(200, 255, 255, 255)
        paint.textSize = 26f
        paint.textAlign = Paint.Align.CENTER
        canvas.drawText("SYNTHETIC CAMERA SCENE", 360f, 770f, paint)
        paint.textSize = 21f
        canvas.drawText("(mimic test — no real camera)", 360f, 805f, paint)
        return BitmapDrawable(activity.resources, bmp)
    }

    private fun render(activity: MainActivity, name: String): Bitmap {
        val decor = activity.window.decorView
        val width = 720
        val height = 1600
        decor.measure(
            View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY)
        )
        decor.layout(0, 0, width, height)
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        decor.draw(Canvas(bmp))
        val file = File(outputDir(), name)
        FileOutputStream(file).use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
        println("Screenshot written: ${file.absolutePath}")
        return bmp
    }

    private fun assertInsideScreen(activity: MainActivity, id: Int, label: String) {
        val view = activity.findViewById<View>(id)
        if (view.visibility != View.VISIBLE) return
        val loc = IntArray(2)
        view.getLocationOnScreen(loc)
        assertTrue("$label left off-screen: ${loc[0]}", loc[0] >= 0)
        assertTrue("$label right off-screen", loc[0] + view.width <= 720)
        assertTrue("$label top off-screen", loc[1] >= 0)
        assertTrue("$label bottom off-screen", loc[1] + view.height <= 1600)
        assertTrue("$label has zero size", view.width > 0 && view.height > 0)
    }

    @Test
    fun `render main settings and recording UI states`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                activity.findViewById<View>(R.id.previewView).background =
                    syntheticScene(activity)
                activity.findViewById<View>(R.id.enableCameraButton).visibility = View.GONE
                // Loaded-face state, as onSourceFaceLoaded leaves it: round
                // thumbnail in the face button, hint gone, status pill up.
                val thumb = Bitmap.createBitmap(180, 180, Bitmap.Config.ARGB_8888)
                val tc = Canvas(thumb)
                val tp = Paint(Paint.ANTI_ALIAS_FLAG)
                tp.color = Color.rgb(214, 164, 128)
                tc.drawRect(0f, 0f, 180f, 180f, tp)
                tp.color = Color.rgb(35, 28, 24)
                tc.drawOval(15f, -30f, 165f, 80f, tp)
                tp.color = Color.rgb(214, 164, 128)
                tc.drawOval(35f, 35f, 145f, 175f, tp)
                tp.color = Color.rgb(35, 28, 24)
                tc.drawCircle(68f, 95f, 7f, tp)
                tc.drawCircle(112f, 95f, 7f, tp)
                tp.color = Color.rgb(176, 84, 92)
                tc.drawOval(72f, 132f, 108f, 150f, tp)
                val onLoaded = MainActivity::class.java.getDeclaredMethod(
                    "onSourceFaceLoaded", Bitmap::class.java, FloatArray::class.java
                )
                onLoaded.isAccessible = true
                onLoaded.invoke(activity, thumb, null)
                activity.findViewById<View>(R.id.faceHint).visibility = View.GONE
                val status = activity.findViewById<TextView>(R.id.statusText)
                status.setText(R.string.status_face_locked)
                status.visibility = View.VISIBLE
                status.alpha = 1f

                render(activity, "app-screen-main.png")
                for ((id, label) in listOf(
                    R.id.swapToggleButton to "swap toggle",
                    R.id.settingsButton to "settings",
                    R.id.faceButton to "face button",
                    R.id.shutterButton to "shutter",
                    R.id.flipButton to "flip",
                    R.id.modeSelector to "mode selector"
                )) assertInsideScreen(activity, id, label)

                // Settings sheet open (real click path), voice changer inside.
                activity.findViewById<View>(R.id.settingsButton).performClick()
                assertTrue(
                    activity.findViewById<View>(R.id.settingsOverlay).visibility ==
                        View.VISIBLE
                )
                // Sheet slide-in animation does not run on the JVM clock;
                // settle it where the animation ends.
                activity.findViewById<View>(R.id.settingsSheet).translationY = 0f
                render(activity, "app-screen-settings.png")
                assertInsideScreen(activity, R.id.settingsSheet, "settings sheet")
                assertInsideScreen(activity, R.id.voiceSwitch, "voice switch")
                assertInsideScreen(activity, R.id.recordVoiceButton, "record voice")
                assertInsideScreen(activity, R.id.swapSwitch, "swap switch")
                // All eleven presets visible, no hidden scrolling.
                val rows = activity.findViewById<android.widget.LinearLayout>(
                    R.id.voicePresetRows
                )
                var chips = 0
                for (i in 0 until rows.childCount) {
                    chips += (rows.getChildAt(i) as android.widget.LinearLayout).childCount
                }
                assertTrue("expected 11 voice presets, got $chips", chips == 11)

                // Recording state, via the real chrome-morphing code path.
                activity.findViewById<View>(R.id.settingsOverlay).visibility = View.GONE
                val setChrome = MainActivity::class.java.getDeclaredMethod(
                    "setRecordingChrome", Boolean::class.javaPrimitiveType
                )
                setChrome.isAccessible = true
                setChrome.invoke(activity, true)
                // Dim animation does not progress on the JVM clock; settle
                // controls at the alpha the animation ends at.
                for (id in listOf(
                    R.id.faceButton, R.id.flipButton, R.id.modePhoto,
                    R.id.modeVideo, R.id.swapToggleButton, R.id.settingsButton
                )) activity.findViewById<View>(id).alpha = 0.35f
                val timer = activity.findViewById<TextView>(R.id.recordingTimer)
                timer.visibility = View.VISIBLE
                timer.text = "● 0:07"
                render(activity, "app-screen-recording.png")
                assertInsideScreen(activity, R.id.recordingTimer, "recording timer")
                assertInsideScreen(activity, R.id.shutterButton, "shutter recording")
            }
        }
    }
}
