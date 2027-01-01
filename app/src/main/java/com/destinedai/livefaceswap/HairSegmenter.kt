package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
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
 * Feasibility verified v1.4.8: ImageSegmenter API exists in
 * tasks-vision 0.10.21 (IMAGE mode, confidence masks). The model
 * (hair_segmenter float32 v1, 781,618 bytes, Apache-2.0) is NOT
 * bundled yet: its SHA-256 could not be verified in the build
 * sandbox (network blocked; face model is pre-seeded), and pinning
 * an unverified checksum into the build download could red CI.
 * So this path is asset-gated: if [HAIR_MODEL_ASSET] is present in
 * assets (future verified pin), the ML matte runs and must pass
 * [hairMlMatteAccepted]; otherwise the caller uses the heuristic
 * matte, itself quality-gated. Never a black box either way.
 */
object HairSegmenter {

    private const val TAG = "HairSegmenter"

    /** Hair confidence grid: [width, height] + row-major probabilities. */
    class HairMask(val width: Int, val height: Int, val confidence: FloatArray)

    fun modelBundled(context: Context): Boolean = try {
        context.assets.list("")?.contains(HAIR_MODEL_ASSET) == true
    } catch (t: Throwable) {
        false
    }

    /**
     * Segments hair in [bitmap]. Blocking — background thread only.
     * Null on any failure (caller falls back to the heuristic matte).
     */
    fun segmentHair(context: Context, bitmap: Bitmap): HairMask? {
        if (!modelBundled(context)) return null
        var segmenter: ImageSegmenter? = null
        return try {
            for (delegate in listOf(Delegate.GPU, Delegate.CPU)) {
                try {
                    val options = ImageSegmenter.ImageSegmenterOptions.builder()
                        .setBaseOptions(
                            BaseOptions.builder()
                                .setModelAssetPath(HAIR_MODEL_ASSET)
                                .setDelegate(delegate)
                                .build()
                        )
                        .setRunningMode(RunningMode.IMAGE)
                        .setOutputConfidenceMasks(true)
                        .setOutputCategoryMask(false)
                        .build()
                    segmenter = ImageSegmenter.createFromOptions(context, options)
                    break
                } catch (t: Throwable) {
                    Log.w(TAG, "Segmenter init failed ($delegate)", t)
                }
            }
            val seg = segmenter ?: return null
            val result = seg.segment(BitmapImageBuilder(bitmap).build())
            val masks = result.confidenceMasks().orElse(null) ?: return null
            // Labels: 0 = background, 1 = hair.
            if (masks.size < 2) return null
            val hairMask = masks[1]
            val width = hairMask.width
            val height = hairMask.height
            if (width <= 0 || height <= 0) return null
            val buffer = ByteBufferExtractor.extract(hairMask)
            buffer.order(ByteOrder.nativeOrder())
            val floats = buffer.asFloatBuffer()
            if (floats.remaining() < width * height) return null
            val confidence = FloatArray(width * height)
            floats.get(confidence)
            for (i in confidence.indices) {
                confidence[i] = confidence[i].coerceIn(0f, 1f)
            }
            HairMask(width, height, confidence)
        } catch (t: Throwable) {
            Log.w(TAG, "Hair segmentation failed; heuristic fallback", t)
            null
        } finally {
            try {
                segmenter?.close()
            } catch (t: Throwable) {
                Log.w(TAG, "Segmenter close failed", t)
            }
        }
    }

    /** Bilinear sample of the confidence grid at normalised [x],[y]. */
    fun sample(mask: HairMask, x: Float, y: Float): Float {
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
