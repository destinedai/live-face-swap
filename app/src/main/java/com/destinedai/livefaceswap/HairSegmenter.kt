package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
import android.os.Looper
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import java.nio.ByteOrder

/**
 * ML hair segmentation on the uploaded photo (once, never per live
 * frame — zero live latency, no competition with the landmarker).
 *
 * v1.5.0 CRASH HARDENING (v1.4.9 phone report: app kept closing on
 * photo input). The segmenter was the prime suspect: it was created
 * and run on the MAIN thread inside lockInSource, GPU delegate
 * first. A native GPU-delegate crash cannot be caught by try/catch,
 * and blocking inference on the UI thread risks ANR-close. Now:
 *  - CPU delegate ONLY (once per photo; CPU is plenty, no GPU risk)
 *  - refuses to run on the main thread
 *  - input downscaled to <=512px longest side
 *  - one failure disables ML for the session (heuristic fallback)
 *  - serialized; mask dimensions validated before allocation
 * Never a black box either way: caller quality-gates the matte.
 */
object HairSegmenter {

    private const val TAG = "HairSegmenter"

    /** Hair confidence grid: [width, height] + row-major probabilities. */
    class HairMask(val width: Int, val height: Int, val confidence: FloatArray)

    internal val gate = SegmenterGate()

    fun modelBundled(context: Context): Boolean = try {
        context.assets.list("")?.contains(HAIR_MODEL_ASSET) == true
    } catch (t: Throwable) {
        false
    }

    /**
     * Segments hair in [bitmap]. Blocking — background thread only;
     * returns null immediately on the main thread. Null on any
     * failure (caller falls back to the heuristic matte).
     */
    @Synchronized
    fun segmentHair(context: Context, bitmap: Bitmap): HairMask? {
        val onMain = Looper.myLooper() == Looper.getMainLooper()
        if (!gate.mayRun(onMain, bitmap.width, bitmap.height)) {
            if (onMain) Log.w(TAG, "Refusing ML hair segmentation on main thread")
            return null
        }
        if (bitmap.isRecycled) return null
        if (!modelBundled(context)) return null
        var segmenter: ImageSegmenter? = null
        var input: Bitmap? = null
        return try {
            val options = ImageSegmenter.ImageSegmenterOptions.builder()
                .setBaseOptions(
                    BaseOptions.builder()
                        .setModelAssetPath(HAIR_MODEL_ASSET)
                        // CPU only: see class doc (native GPU crash risk).
                        .setDelegate(Delegate.CPU)
                        .build()
                )
                .setRunningMode(RunningMode.IMAGE)
                .setOutputConfidenceMasks(true)
                .setOutputCategoryMask(false)
                .build()
            segmenter = ImageSegmenter.createFromOptions(context, options)
            val scale = segmenterInputScale(bitmap.width, bitmap.height)
            input = if (scale >= 1f) bitmap else Bitmap.createScaledBitmap(
                bitmap,
                maxOf(1, (bitmap.width * scale).toInt()),
                maxOf(1, (bitmap.height * scale).toInt()),
                true
            )
            val result = segmenter.segment(BitmapImageBuilder(input).build())
            val masks = result.confidenceMasks().orElse(null)
                ?: throw IllegalStateException("No confidence masks")
            // Labels: 0 = background, 1 = hair.
            if (masks.size < 2) throw IllegalStateException("Hair mask missing")
            val hairMask = masks[1]
            val width = hairMask.width
            val height = hairMask.height
            val buffer = ByteBufferExtractor.extract(hairMask)
            buffer.order(ByteOrder.nativeOrder())
            val floats = buffer.asFloatBuffer()
            if (!hairMaskSane(width, height, floats.remaining())) {
                throw IllegalStateException("Insane hair mask ${width}x$height")
            }
            val confidence = FloatArray(width * height)
            floats.get(confidence)
            for (i in confidence.indices) {
                val v = confidence[i]
                confidence[i] = if (v.isNaN() || v.isInfinite()) 0f
                else v.coerceIn(0f, 1f)
            }
            HairMask(width, height, confidence)
        } catch (t: Throwable) {
            // One failure = ML off for the session; heuristic matte
            // takes over. Photo input must never close the app.
            gate.recordFailure()
            Log.w(TAG, "Hair segmentation failed; ML disabled for session", t)
            null
        } finally {
            try {
                segmenter?.close()
            } catch (t: Throwable) {
                Log.w(TAG, "Segmenter close failed", t)
            }
            if (input != null && input !== bitmap && !input.isRecycled) {
                input.recycle()
            }
        }
    }

    /** Bilinear sample of the confidence grid at normalised [x],[y]. */
    fun sample(mask: HairMask, x: Float, y: Float): Float {
        if (mask.width <= 0 || mask.height <= 0 || mask.confidence.isEmpty()) return 0f
        val fx = (x.coerceIn(0f, 1f) * (mask.width - 1))
        val fy = (y.coerceIn(0f, 1f) * (mask.height - 1))
        val x0 = fx.toInt().coerceIn(0, mask.width - 1)
        val y0 = fy.toInt().coerceIn(0, mask.height - 1)
        val x1 = minOf(x0 + 1, mask.width - 1)
        val y1 = minOf(y0 + 1, mask.height - 1)
        val tx = fx - x0
        val ty = fy - y0
        val top = mask.confidence[y0 * mask.width + x0] * (1f - tx) +
            mask.confidence[y0 * mask.width + x1] * tx
        val bottom = mask.confidence[y1 * mask.width + x0] * (1f - tx) +
            mask.confidence[y1 * mask.width + x1] * tx
        return top * (1f - ty) + bottom * ty
    }
}
