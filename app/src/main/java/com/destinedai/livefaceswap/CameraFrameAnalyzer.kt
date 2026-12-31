package com.destinedai.livefaceswap

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import android.util.Log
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

    /**
     * Normalised face bounding box from the latest landmarks, used to sample
     * skin colour from the face itself instead of a fixed centre rectangle
     * (which averages in wall, hair and shirt whenever the face is off-centre
     * and then "colour-matches" the swapped face to the background).
     */
    @Volatile
    private var faceRegion: FloatArray? = null

    fun setFaceRegion(landmarks: FloatArray?) {
        if (landmarks == null || landmarks.size < 4) {
            faceRegion = null
            return
        }
        var minX = 1f; var minY = 1f; var maxX = 0f; var maxY = 0f
        var i = 0
        while (i < landmarks.size / 2) {
            minX = minOf(minX, landmarks[i * 2]); maxX = maxOf(maxX, landmarks[i * 2])
            minY = minOf(minY, landmarks[i * 2 + 1]); maxY = maxOf(maxY, landmarks[i * 2 + 1])
            i += 4
        }
        faceRegion = floatArrayOf(minX, minY, maxX, maxY)
    }

    override fun analyze(image: ImageProxy) {
        try {
            val width = image.width
            val height = image.height
            val plane = image.planes[0]
            val buffer = plane.buffer

            // RGBA_8888 guarantees 4 bytes/pixel; refuse anything else
            // rather than copying garbage into the tracking frame.
            if (plane.pixelStride != BYTES_PER_PIXEL) {
                Log.w(TAG, "Unexpected pixelStride ${plane.pixelStride}")
                return
            }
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
            Log.w(TAG, "Frame analysis failed", t)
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

    /** Average colour over the tracked face region (inset), else centre. */
    private fun sampleAverageColor(bitmap: Bitmap): Int? {
        val region = faceRegion
        val startX: Int; val endX: Int; val startY: Int; val endY: Int
        if (region != null && region[2] > region[0] && region[3] > region[1]) {
            // Inset 28% so hair/edge/background stay out of the average.
            val insetX = (region[2] - region[0]) * 0.28f
            val insetY = (region[3] - region[1]) * 0.28f
            startX = ((region[0] + insetX) * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
            endX = ((region[2] - insetX) * bitmap.width).toInt().coerceIn(startX + 1, bitmap.width)
            startY = ((region[1] + insetY) * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
            endY = ((region[3] - insetY) * bitmap.height).toInt().coerceIn(startY + 1, bitmap.height)
        } else {
            startX = bitmap.width / 4
            endX = bitmap.width * 3 / 4
            startY = bitmap.height / 5
            endY = bitmap.height * 3 / 5
        }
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
                x += maxOf(4, (endX - startX) / 16)
            }
            y += maxOf(4, (endY - startY) / 16)
        }
        if (count == 0) return null
        return Color.rgb((r / count).toInt(), (g / count).toInt(), (b / count).toInt())
    }

    companion object {
        private const val TAG = "CameraFrameAnalyzer"
        private const val BYTES_PER_PIXEL = 4
        private const val POOL_SIZE = 4
        private const val COLOUR_SAMPLE_EVERY_FRAMES = 20L
    }
}
