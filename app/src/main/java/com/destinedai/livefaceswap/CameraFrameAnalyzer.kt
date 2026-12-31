package com.destinedai.livefaceswap

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer

/**
 * Converts CameraX analysis frames into upright bitmaps for MediaPipe.
 *
 * Frames arrive in sensor orientation as RGBA_8888. Each frame is:
 *  1. copied into a reusable source bitmap (respecting row stride),
 *  2. rotated upright and, for the front camera, mirrored — so landmark
 *     coordinates match exactly what the mirrored preview shows,
 *  3. handed to the landmarker.
 *
 * Rotated bitmaps come from a small pool of four, because MediaPipe reads
 * the bitmap asynchronously; reusing a single bitmap could overwrite a frame
 * that is still being processed. Combined with CameraX
 * STRATEGY_KEEP_ONLY_LATEST, frames are dropped rather than queued, which
 * keeps latency as low as the device allows.
 *
 * A few times per second it also samples the average colour of the centre
 * of the frame (where the face normally is) for colour matching.
 */
class CameraFrameAnalyzer(
    private val isFrontCamera: () -> Boolean,
    private val onFrame: (Bitmap) -> Unit,
    private val onCameraAverageColor: (Int) -> Unit
) : ImageAnalysis.Analyzer {

    private var sourceBitmap: Bitmap? = null
    private var rowBuffer: ByteBuffer? = null
    private val bitmapPool = arrayOfNulls<Bitmap>(POOL_SIZE)
    private var poolIndex = 0
    private val matrix = Matrix()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    /** Reused every frame — no per-frame Canvas allocation. */
    private val canvas = Canvas()
    private var rowArray: ByteArray? = null
    private var frameCount = 0L

    override fun analyze(image: ImageProxy) {
        try {
            val width = image.width
            val height = image.height
            val plane = image.planes[0]
            val buffer = plane.buffer

            val src = obtainSourceBitmap(width, height)
            if (plane.rowStride == width * BYTES_PER_PIXEL) {
                buffer.rewind()
                src.copyPixelsFromBuffer(buffer)
            } else {
                copyWithRowStride(buffer, plane.rowStride, width, height, src)
            }

            val rotation = image.imageInfo.rotationDegrees
            val uprightWidth = if (rotation == 90 || rotation == 270) height else width
            val uprightHeight = if (rotation == 90 || rotation == 270) width else height
            val upright = obtainPoolBitmap(uprightWidth, uprightHeight)

            matrix.reset()
            matrix.postRotate(rotation.toFloat(), width / 2f, height / 2f)
            matrix.postTranslate((uprightWidth - width) / 2f, (uprightHeight - height) / 2f)
            if (isFrontCamera()) {
                // Mirror to match the front-camera preview (selfie view).
                matrix.postScale(-1f, 1f, uprightWidth / 2f, uprightHeight / 2f)
            }
            canvas.setBitmap(upright)
            canvas.drawBitmap(src, matrix, paint)

            frameCount++
            if (frameCount % COLOUR_SAMPLE_EVERY_FRAMES == 0L) {
                sampleAverageColor(upright)?.let(onCameraAverageColor)
            }

            onFrame(upright)
        } catch (t: Throwable) {
            // A single bad frame must never crash the camera pipeline.
            android.util.Log.w(TAG, "Frame analysis failed", t)
        } finally {
            image.close()
        }
    }

    private fun obtainSourceBitmap(width: Int, height: Int): Bitmap {
        val existing = sourceBitmap
        if (existing != null && existing.width == width && existing.height == height) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            .also { sourceBitmap = it }
    }

    private fun obtainPoolBitmap(width: Int, height: Int): Bitmap {
        poolIndex = (poolIndex + 1) % POOL_SIZE
        val existing = bitmapPool[poolIndex]
        if (existing != null && existing.width == width && existing.height == height) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            .also { bitmapPool[poolIndex] = it }
    }

    private fun copyWithRowStride(
        buffer: ByteBuffer,
        rowStride: Int,
        width: Int,
        height: Int,
        target: Bitmap
    ) {
        val rowBytes = width * BYTES_PER_PIXEL
        val packed = rowBuffer?.takeIf { it.capacity() >= rowBytes * height }
            ?: ByteBuffer.allocateDirect(rowBytes * height).also { rowBuffer = it }
        packed.clear()
        val duplicate = buffer.duplicate()
        val row = rowArray?.takeIf { it.size >= rowBytes }
            ?: ByteArray(rowBytes).also { rowArray = it }
        for (y in 0 until height) {
            duplicate.position(y * rowStride)
            duplicate.get(row, 0, rowBytes)
            packed.put(row)
        }
        packed.rewind()
        target.copyPixelsFromBuffer(packed)
    }

    /** Average colour of a coarse grid over the central face area. */
    private fun sampleAverageColor(bitmap: Bitmap): Int? {
        val startX = bitmap.width / 4
        val endX = bitmap.width * 3 / 4
        val startY = bitmap.height / 5
        val endY = bitmap.height * 3 / 5
        var r = 0L
        var g = 0L
        var b = 0L
        var count = 0
        var y = startY
        while (y < endY) {
            var x = startX
            while (x < endX) {
                val pixel = bitmap.getPixel(x, y)
                r += Color.red(pixel)
                g += Color.green(pixel)
                b += Color.blue(pixel)
                count++
                x += SAMPLE_STEP_PX
            }
            y += SAMPLE_STEP_PX
        }
        if (count == 0) return null
        return Color.rgb((r / count).toInt(), (g / count).toInt(), (b / count).toInt())
    }

    companion object {
        private const val TAG = "CameraFrameAnalyzer"
        private const val BYTES_PER_PIXEL = 4
        private const val POOL_SIZE = 4
        private const val COLOUR_SAMPLE_EVERY_FRAMES = 20L
        private const val SAMPLE_STEP_PX = 24
    }
}
