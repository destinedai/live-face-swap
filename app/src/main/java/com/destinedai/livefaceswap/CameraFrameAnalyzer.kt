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
    private val onCameraAverageColor: (Int) -> Unit,
    private val onCameraColourStats: (ColourStats) -> Unit = {},
    private val onDirectionalLight: (leftLum: Float, rightLum: Float, noiseStd: Float) -> Unit = { _, _, _ -> },
    private val onDiscrepancyGrid: (grid: FloatArray, cols: Int, rows: Int, region: FloatArray) -> Unit = { _, _, _, _ -> }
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
    // Preallocated sampling buffers (v1.4.8 pipeline audit): one pixel
    // buffer for the face crop, one discrepancy grid, reused forever.
    private var cropPixels: IntArray? = null
    private val discrepancyGrid = FloatArray(GRID_COLS * GRID_ROWS * 4)
    private val discrepancyRegion = FloatArray(4)

    /**
     * Normalised face bounding box from the latest landmarks, used to sample
     * skin colour from the face itself instead of a fixed centre rectangle
     * (which averages in wall, hair and shirt whenever the face is off-centre
     * and then "colour-matches" the swapped face to the background).
     */
    @Volatile
    private var faceRegion: FloatArray? = null

    /**
     * Automatic quality step (1.0 / 0.75 / 0.5) driven by measured
     * inference time. The upright frame handed to MediaPipe (and the
     * recorder) is scaled by this factor; landmark coordinates are
     * normalised, so mapping is unaffected.
     */
    @Volatile
    var analysisScale: Float = 1f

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

            // Zoom correctness: CameraX applies the zoom crop to every
            // use case and reports it as the analysis frame's cropRect,
            // while the pixel buffer still holds the full frame. Crop to
            // cropRect BEFORE inference so landmarks are normalised to
            // the zoomed frame the preview shows; ignoring cropRect
            // would offset/shrink the mesh at every zoom above 1x.
            val crop = image.cropRect
            val cropLeft = crop.left.coerceIn(0, width - 1)
            val cropTop = crop.top.coerceIn(0, height - 1)
            val cropWidth = crop.width().coerceIn(1, width - cropLeft)
            val cropHeight = crop.height().coerceIn(1, height - cropTop)

            val rotation = image.imageInfo.rotationDegrees
            val rotatedWidth = if (rotation == 90 || rotation == 270) cropHeight else cropWidth
            val rotatedHeight = if (rotation == 90 || rotation == 270) cropWidth else cropHeight
            val scale = analysisScale.coerceIn(0.25f, 1f)
            val uprightWidth = maxOf(1, (rotatedWidth * scale).toInt())
            val uprightHeight = maxOf(1, (rotatedHeight * scale).toInt())
            val upright = obtainPoolBitmap(uprightWidth, uprightHeight)

            matrix.reset()
            matrix.postTranslate(-cropLeft.toFloat(), -cropTop.toFloat())
            matrix.postRotate(rotation.toFloat(), cropWidth / 2f, cropHeight / 2f)
            matrix.postTranslate(
                (rotatedWidth - cropWidth) / 2f,
                (rotatedHeight - cropHeight) / 2f
            )
            if (scale != 1f) matrix.postScale(scale, scale)
            if (isFrontCamera()) {
                // Mirror to match the front-camera preview (selfie view).
                matrix.postScale(-1f, 1f, uprightWidth / 2f, uprightHeight / 2f)
            }
            canvas.setBitmap(upright)
            canvas.drawBitmap(src, matrix, paint)

            frameCount++
            if (frameCount % COLOUR_SAMPLE_EVERY_FRAMES == 0L) {
                sampleAverageColor(upright)?.let(onCameraAverageColor)
                sampleColourStats(upright)?.let(onCameraColourStats)
                sampleDirectionalLight(upright)?.let {
                    onDirectionalLight(it[0], it[1], it[2])
                }
                sampleDiscrepancyGrid(upright)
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

    /** Mean/std skin colour over the tracked face region (inset). */
    private fun sampleColourStats(bitmap: Bitmap): ColourStats? {
        val region = faceRegion ?: return null
        if (region[2] <= region[0] || region[3] <= region[1]) return null
        val insetX = (region[2] - region[0]) * 0.30f
        val insetY = (region[3] - region[1]) * 0.30f
        val startX = ((region[0] + insetX) * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
        val endX = ((region[2] - insetX) * bitmap.width).toInt().coerceIn(startX + 1, bitmap.width)
        val startY = ((region[1] + insetY) * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
        val endY = ((region[3] - insetY) * bitmap.height).toInt().coerceIn(startY + 1, bitmap.height)
        // Downsampled crop: ~112x112 sample grid over the skin region
        // (96-128 target), read via one preallocated getPixels block.
        val cropW = endX - startX
        val cropH = endY - startY
        val pixels = cropPixels?.takeIf { it.size >= cropW * cropH }
            ?: IntArray(cropW * cropH).also { cropPixels = it }
        bitmap.getPixels(pixels, 0, cropW, startX, startY, cropW, cropH)
        val stepX = maxOf(1, cropW / 112)
        val stepY = maxOf(1, cropH / 112)
        var count = 0
        var sumR = 0.0; var sumG = 0.0; var sumB = 0.0
        var sqR = 0.0; var sqG = 0.0; var sqB = 0.0
        var y = 0
        while (y < cropH) {
            var x = 0
            while (x < cropW) {
                val pixel = pixels[y * cropW + x]
                val r = Color.red(pixel).toDouble()
                val g = Color.green(pixel).toDouble()
                val b = Color.blue(pixel).toDouble()
                sumR += r; sumG += g; sumB += b
                sqR += r * r; sqG += g * g; sqB += b * b
                count++
                x += stepX
            }
            y += stepY
        }
        if (count < 8) return null
        fun meanStd(sum: Double, sq: Double): Pair<Float, Float> {
            val mean = sum / count
            val variance = maxOf(0.0, sq / count - mean * mean)
            return mean.toFloat() to kotlin.math.sqrt(variance).toFloat()
        }
        val (mr, sr) = meanStd(sumR, sqR)
        val (mg, sg) = meanStd(sumG, sqG)
        val (mb, sb) = meanStd(sumB, sqB)
        return ColourStats(mr, mg, mb, sr, sg, sb)
    }

    /**
     * Left/right face luminance (directional lighting) + camera noise
     * estimate (mean absolute neighbour difference in the face region).
     * Returns [leftLum, rightLum, noiseStd] or null without a face.
     */
    private fun sampleDirectionalLight(bitmap: Bitmap): FloatArray? {
        val region = faceRegion ?: return null
        if (region[2] <= region[0] || region[3] <= region[1]) return null
        val insetX = (region[2] - region[0]) * 0.18f
        val insetY = (region[3] - region[1]) * 0.25f
        val startX = ((region[0] + insetX) * bitmap.width).toInt().coerceIn(0, bitmap.width - 2)
        val endX = ((region[2] - insetX) * bitmap.width).toInt().coerceIn(startX + 2, bitmap.width)
        val startY = ((region[1] + insetY) * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
        val endY = ((region[3] - insetY) * bitmap.height).toInt().coerceIn(startY + 1, bitmap.height)
        val midX = (startX + endX) / 2
        var leftSum = 0.0; var leftCount = 0
        var rightSum = 0.0; var rightCount = 0
        var noiseSum = 0.0; var noiseCount = 0
        var y = startY
        while (y < endY) {
            var x = startX
            while (x < endX - 1) {
                val p = bitmap.getPixel(x, y)
                val lum = 0.299 * Color.red(p) + 0.587 * Color.green(p) + 0.114 * Color.blue(p)
                if (x < midX) { leftSum += lum; leftCount++ }
                else { rightSum += lum; rightCount++ }
                val q = bitmap.getPixel(x + 1, y)
                val lumQ = 0.299 * Color.red(q) + 0.587 * Color.green(q) + 0.114 * Color.blue(q)
                noiseSum += kotlin.math.abs(lum - lumQ); noiseCount++
                x += maxOf(3, (endX - startX) / 24)
            }
            y += maxOf(3, (endY - startY) / 16)
        }
        if (leftCount == 0 || rightCount == 0 || noiseCount == 0) return null
        return floatArrayOf(
            (leftSum / leftCount).toFloat(),
            (rightSum / rightCount).toFloat(),
            (noiseSum / noiseCount).toFloat()
        )
    }

    /**
     * 16x16 live colour/texture grid over the face region for the
     * occlusion discrepancy mask. Each cell: mean r,g,b + local std.
     */
    private fun sampleDiscrepancyGrid(bitmap: Bitmap) {
        val region = faceRegion ?: return
        if (region[2] <= region[0] || region[3] <= region[1]) return
        val startX = (region[0] * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
        val endX = (region[2] * bitmap.width).toInt().coerceIn(startX + 1, bitmap.width)
        val startY = (region[1] * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
        val endY = (region[3] * bitmap.height).toInt().coerceIn(startY + 1, bitmap.height)
        val cropW = endX - startX
        val cropH = endY - startY
        val pixels = cropPixels?.takeIf { it.size >= cropW * cropH }
            ?: IntArray(cropW * cropH).also { cropPixels = it }
        bitmap.getPixels(pixels, 0, cropW, startX, startY, cropW, cropH)
        for (gy in 0 until GRID_ROWS) {
            for (gx in 0 until GRID_COLS) {
                val cellX0 = gx * cropW / GRID_COLS
                val cellX1 = maxOf(cellX0 + 1, (gx + 1) * cropW / GRID_COLS)
                val cellY0 = gy * cropH / GRID_ROWS
                val cellY1 = maxOf(cellY0 + 1, (gy + 1) * cropH / GRID_ROWS)
                var n = 0
                var sumR = 0.0; var sumG = 0.0; var sumB = 0.0; var sq = 0.0
                var y = cellY0
                while (y < cellY1) {
                    var x = cellX0
                    while (x < cellX1) {
                        val pixel = pixels[y * cropW + x]
                        val r = Color.red(pixel).toDouble()
                        val g = Color.green(pixel).toDouble()
                        val b = Color.blue(pixel).toDouble()
                        sumR += r; sumG += g; sumB += b
                        val lum = 0.299 * r + 0.587 * g + 0.114 * b
                        sq += lum * lum
                        n++
                        x += maxOf(1, (cellX1 - cellX0) / 6)
                    }
                    y += maxOf(1, (cellY1 - cellY0) / 6)
                }
                val base = (gy * GRID_COLS + gx) * 4
                if (n == 0) {
                    discrepancyGrid[base + 3] = 0f
                    continue
                }
                val meanLum = (0.299 * sumR + 0.587 * sumG + 0.114 * sumB) / n
                val variance = maxOf(0.0, sq / n - meanLum * meanLum)
                discrepancyGrid[base] = (sumR / n).toFloat()
                discrepancyGrid[base + 1] = (sumG / n).toFloat()
                discrepancyGrid[base + 2] = (sumB / n).toFloat()
                discrepancyGrid[base + 3] = kotlin.math.sqrt(variance).toFloat()
            }
        }
        discrepancyRegion[0] = region[0]; discrepancyRegion[1] = region[1]
        discrepancyRegion[2] = region[2]; discrepancyRegion[3] = region[3]
        onDiscrepancyGrid(discrepancyGrid, GRID_COLS, GRID_ROWS, discrepancyRegion)
    }

    companion object {
        private const val TAG = "CameraFrameAnalyzer"
        private const val BYTES_PER_PIXEL = 4
        private const val POOL_SIZE = 4
        // v1.4.8: sample every 3 frames (~10Hz) from a downsampled
        // 112px crop; stats smoothed alpha 0.2 in the overlay.
        private const val COLOUR_SAMPLE_EVERY_FRAMES = 3L
        private const val GRID_COLS = 16
        private const val GRID_ROWS = 16
    }
}
