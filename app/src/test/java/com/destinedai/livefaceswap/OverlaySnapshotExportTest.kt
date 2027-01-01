package com.destinedai.livefaceswap

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.view.View
import androidx.test.core.app.ActivityScenario
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadows.ShadowSystemClock

/**
 * Exports the real overlay mesh snapshot (vertices, alphas, culled indices)
 * for a synthetic face template, so it can be rendered off-device and
 * inspected visually (alignment, feathering, mouth hole) when no emulator
 * can boot. Also asserts the mouth interior is unmeshed, edge vertices are
 * feathered, and face-lost clears the snapshot.
 *
 * Legacy graphics: Robolectric's native Skia segfaults inside
 * drawVertices' tri-colour shader on this host; snapshot publication
 * happens before that call and is what is under test.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
@GraphicsMode(GraphicsMode.Mode.LEGACY)
class OverlaySnapshotExportTest {

    /** Plausible frontal face template: seeded feature rings + Laplacian fill. */
    private fun templateLandmarks(mouthOpen: Float = 0f): FloatArray {
        val pts = Array(FaceMesh.VERTEX_COUNT) { floatArrayOf(0.5f, 0.5f) }
        val fixed = BooleanArray(FaceMesh.VERTEX_COUNT)
        fun ring(indices: IntArray, cx: Float, cy: Float, rx: Float, ry: Float) {
            indices.forEachIndexed { i, index ->
                val a = -PI / 2 + 2 * PI * i / indices.size
                pts[index] = floatArrayOf(
                    cx + rx * cos(a).toFloat(), cy + ry * sin(a).toFloat()
                )
                fixed[index] = true
            }
        }
        fun arc(indices: IntArray, cx: Float, cy: Float, rx: Float, ry: Float) {
            indices.forEachIndexed { i, index ->
                val t = i.toFloat() / (indices.size - 1)
                val a = PI * (1 - t)
                pts[index] = floatArrayOf(
                    cx + rx * cos(a).toFloat(), cy - ry * sin(a).toFloat()
                )
                fixed[index] = true
            }
        }
        ring(FaceMesh.FACE_OVAL, 0.5f, 0.5f, 0.30f, 0.38f)
        ring(
            intArrayOf(33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
            0.38f, 0.42f, 0.070f, 0.026f
        )
        ring(
            intArrayOf(362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
            0.62f, 0.42f, 0.070f, 0.026f
        )
        arc(intArrayOf(70, 63, 105, 66, 107, 55, 65, 52, 53, 46), 0.38f, 0.375f, 0.085f, 0.028f)
        arc(intArrayOf(336, 296, 334, 293, 300, 276, 283, 282, 295, 285), 0.62f, 0.375f, 0.085f, 0.028f)
        val outerLips = intArrayOf(
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
            291, 375, 321, 405, 314, 17, 84, 181, 91, 146
        )
        val innerLips = intArrayOf(
            78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
            308, 324, 318, 402, 317, 14, 87, 178, 88, 95
        )
        ring(outerLips, 0.5f, 0.685f, 0.110f, 0.045f + mouthOpen * 0.5f)
        ring(innerLips, 0.5f, 0.685f, 0.085f, 0.018f + mouthOpen)
        // Nose bridge, tip and nostrils.
        val nose = mapOf(
            168 to (0.5f to 0.40f), 6 to (0.5f to 0.45f), 197 to (0.5f to 0.50f),
            195 to (0.5f to 0.54f), 5 to (0.5f to 0.57f), 4 to (0.5f to 0.585f),
            1 to (0.5f to 0.575f), 2 to (0.5f to 0.615f),
            98 to (0.455f to 0.60f), 97 to (0.47f to 0.615f),
            326 to (0.545f to 0.60f), 327 to (0.53f to 0.615f),
            234 to (0.20f to 0.50f), 454 to (0.80f to 0.50f)
        )
        for ((index, xy) in nose) {
            pts[index] = floatArrayOf(xy.first, xy.second)
            fixed[index] = true
        }
        // Laplacian fill: every unseeded vertex relaxes to its neighbours.
        val neighbours = Array(FaceMesh.VERTEX_COUNT) { mutableSetOf<Int>() }
        for (t in FaceMesh.TRIANGLES.indices step 3) {
            val a = FaceMesh.TRIANGLES[t]
            val b = FaceMesh.TRIANGLES[t + 1]
            val c = FaceMesh.TRIANGLES[t + 2]
            neighbours[a] += b; neighbours[a] += c
            neighbours[b] += a; neighbours[b] += c
            neighbours[c] += a; neighbours[c] += b
        }
        repeat(400) {
            for (i in pts.indices) {
                if (fixed[i] || neighbours[i].isEmpty()) continue
                var sx = 0f; var sy = 0f
                for (n in neighbours[i]) { sx += pts[n][0]; sy += pts[n][1] }
                pts[i][0] = sx / neighbours[i].size
                pts[i][1] = sy / neighbours[i].size
            }
        }
        val flat = FloatArray(FaceMesh.VERTEX_COUNT * 2)
        for (i in pts.indices) {
            flat[i * 2] = pts[i][0]
            flat[i * 2 + 1] = pts[i][1]
        }
        return flat
    }

    @Test
    fun `snapshot opaque oval feather rings mouth cutout and clears on face lost`() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val overlay = activity.findViewById<FaceSwapOverlayView>(R.id.overlayView)
                overlay.measure(
                    View.MeasureSpec.makeMeasureSpec(720, View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(960, View.MeasureSpec.EXACTLY)
                )
                overlay.layout(0, 0, 720, 960)

                val source = Bitmap.createBitmap(480, 480, Bitmap.Config.ARGB_8888)
                Canvas(source).drawColor(Color.rgb(232, 184, 150))
                overlay.setSource(source, templateLandmarks(), Color.rgb(232, 184, 150))
                // Target: mouth open, so the mouth hole matters.
                val canvas = Canvas(Bitmap.createBitmap(720, 960, Bitmap.Config.ARGB_8888))
                val onDraw = FaceSwapOverlayView::class.java
                    .getDeclaredMethod("onDraw", Canvas::class.java)
                onDraw.isAccessible = true
                // A few frames so the blend-in ramp reaches full opacity.
                // jawOpen blendshape drives the cutout (template mouth
                // width is degenerate, geometry openness reads 0).
                overlay.updateBlendshapes(
                    FloatArray(BLENDSHAPE_NAMES.size).also { it[BS_JAW_OPEN] = 1f }
                )
                repeat(20) {
                    ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(16))
                    overlay.updateTarget(templateLandmarks(mouthOpen = 0.035f), 480, 640)
                    onDraw.invoke(overlay, canvas)
                }

                val snapshot = overlay.meshSnapshot()
                assertNotNull(snapshot)
                snapshot!!
                // v1.4.6: centre AND oval opaque; feather in border ring outside.
                assertTrue("centre alpha", snapshot.alphas[1] > 0.99f)
                val ovalAlphas = FaceMesh.FACE_OVAL.map { snapshot.alphas[it] }
                assertTrue("oval opaque full coverage", ovalAlphas.min() > 0.99f)
                // v1.4.8: three smoothstep feather rings from the
                // undisplaced oval (0.72 / 0.26 / 0).
                val ring1 = (FaceMesh.VERTEX_COUNT until FaceMesh.VERTEX_COUNT + 36)
                    .map { snapshot.alphas[it] }
                val ring2 = (FaceMesh.VERTEX_COUNT + 36 until FaceMesh.VERTEX_COUNT + 72)
                    .map { snapshot.alphas[it] }
                val outerAlphas = (FaceMesh.VERTEX_COUNT + 72 until snapshot.alphas.size)
                    .map { snapshot.alphas[it] }
                assertTrue("ring1 smoothstep", ring1.max() in 0.6f..0.85f)
                assertTrue("ring2 smoothstep", ring2.max() in 0.15f..0.4f)
                assertTrue("outer ring transparent", outerAlphas.max() < 0.01f)
                assertEquals(FaceMesh.VERTEX_COUNT + 108, snapshot.alphas.size)
                // Mouth hole: no triangle fully inside the inner lips.
                val innerLips = setOf(
                    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
                    308, 324, 318, 402, 317, 14, 87, 178, 88, 95
                )
                var mouthTriangles = 0
                for (t in snapshot.indices.indices step 3) {
                    val a = snapshot.indices[t].toInt()
                    val b = snapshot.indices[t + 1].toInt()
                    val c = snapshot.indices[t + 2].toInt()
                    if (a in innerLips && b in innerLips && c in innerLips) mouthTriangles++
                }
                // v1.4.8: mouth open => interior culled, inner ring alpha 0,
                // real teeth show (warm fill is a ring under the collar).
                assertTrue("mouth interior cut out", mouthTriangles == 0)
                assertTrue("inner lip alpha zero",
                    innerLips.all { snapshot.alphas[it] < 0.01f })
                assertTrue("mesh has triangles", snapshot.indices.size > 2000)
                // No visible triangulation: every interior vertex (inside
                // 80% of the face ellipse) must be fully opaque and
                // uniform, so alpha interpolation can never draw the
                // triangle pattern across the face. Only the boundary
                // band feathers.
                var interiorCount = 0
                for (i in 0 until FaceMesh.VERTEX_COUNT) {
                    if (i in innerLips) continue // cutout collar, alpha 0 by design
                    if (i in EYE_INTERIOR_LANDMARKS) continue // v1.4.9 catchlight alpha 0.75 by design
                    val ex = (snapshot.vertices[i * 2] - 0.5f) / 0.315f
                    val ey = (snapshot.vertices[i * 2 + 1] - 0.5f) / 0.40f
                    if (ex * ex + ey * ey < 0.64f) {
                        interiorCount++
                        assertTrue(
                            "interior vertex $i alpha ${snapshot.alphas[i]}",
                            snapshot.alphas[i] > 0.99f
                        )
                    }
                }
                assertTrue("interior sampled", interiorCount > 100)

                // Export for off-device visual rendering, when asked.
                System.getenv("SCREENSHOT_DIR")?.let { dir ->
                    val json = buildString {
                        append("{\"vertices\":[")
                        append(snapshot.vertices.joinToString(","))
                        append("],\"texCoords\":[")
                        append(snapshot.texCoords.joinToString(","))
                        append("],\"alphas\":[")
                        append(snapshot.alphas.joinToString(","))
                        append("],\"indices\":[")
                        append(snapshot.indices.joinToString(","))
                        append("]}")
                    }
                    File(dir, "overlay-snapshot.json").writeText(json)
                    println("Snapshot exported: ${snapshot.indices.size / 3} triangles")
                }

                // Face lost (phone dropped): snapshot must clear, no mask left.
                repeat(90) {
                    ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(16))
                    overlay.updateTarget(null, 0, 0)
                    onDraw.invoke(overlay, canvas)
                }
                assertNull(overlay.meshSnapshot())

                // Face back: snapshot returns immediately (blend-back ASAP).
                overlay.updateTarget(templateLandmarks(), 480, 640)
                onDraw.invoke(overlay, canvas)
                assertNotNull("blend back on first reacquired frame", overlay.meshSnapshot())
            }
        }
    }
}
