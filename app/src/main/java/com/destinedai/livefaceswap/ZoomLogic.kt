package com.destinedai.livefaceswap

import kotlin.math.ln
import kotlin.math.exp

/**
 * Pure zoom + adaptive-quality maths, unit-tested on the JVM.
 *
 * Zoom is always clamped to the bound camera's real reported range
 * (front cameras commonly cap lower than back cameras) — the UI never
 * shows a ratio the hardware is not actually delivering.
 */
object ZoomLogic {

    /** Clamps [ratio] into the camera's real [minRatio]..[maxRatio] range. */
    fun clampZoom(ratio: Float, minRatio: Float, maxRatio: Float): Float {
        val min = if (minRatio.isFinite() && minRatio > 0f) minRatio else 1f
        val max = if (maxRatio.isFinite() && maxRatio >= min) maxRatio else min
        if (!ratio.isFinite()) return min
        return ratio.coerceIn(min, max)
    }

    /** Pinch: multiply the ratio at gesture start by the pinch scale factor. */
    fun pinchZoom(
        startRatio: Float,
        scaleFactor: Float,
        minRatio: Float,
        maxRatio: Float
    ): Float {
        if (!scaleFactor.isFinite() || scaleFactor <= 0f) {
            return clampZoom(startRatio, minRatio, maxRatio)
        }
        return clampZoom(startRatio * scaleFactor, minRatio, maxRatio)
    }

    /**
     * Double-tap toggles 1x <-> 2x (or the camera max when that is below
     * 2x). A camera with no zoom range stays at its only ratio.
     */
    fun doubleTapTarget(current: Float, minRatio: Float, maxRatio: Float): Float {
        val min = clampZoom(minRatio, minRatio, maxRatio)
        val max = clampZoom(maxRatio, minRatio, maxRatio)
        if (max <= min + 0.01f) return min
        val zoomedIn = minOf(2f, max)
        return if (current > min + 0.05f) min else zoomedIn
    }

    /** Slider position 0..1 -> ratio, logarithmic so travel feels even. */
    fun sliderToZoom(position: Float, minRatio: Float, maxRatio: Float): Float {
        val min = clampZoom(minRatio, minRatio, maxRatio)
        val max = clampZoom(maxRatio, minRatio, maxRatio)
        if (max <= min) return min
        val t = position.coerceIn(0f, 1f)
        return exp(ln(min) + (ln(max) - ln(min)) * t)
    }

    /** Ratio -> slider position 0..1 (inverse of [sliderToZoom]). */
    fun zoomToSlider(ratio: Float, minRatio: Float, maxRatio: Float): Float {
        val min = clampZoom(minRatio, minRatio, maxRatio)
        val max = clampZoom(maxRatio, minRatio, maxRatio)
        if (max <= min) return 0f
        val clamped = clampZoom(ratio, min, max)
        return ((ln(clamped) - ln(min)) / (ln(max) - ln(min))).coerceIn(0f, 1f)
    }

    /**
     * Centre crop rectangle (left, top, width, height) for digital zoom
     * [ratio] inside a [fullWidth]x[fullHeight] frame. This is the same
     * centre-crop geometry CameraX applies for setZoomRatio and reports
     * back through ImageProxy.cropRect; the analyzer crops to that rect
     * before inference so landmarks are normalised to the zoomed frame
     * the preview shows — mesh, photo and recording stay aligned.
     */
    fun zoomCropRect(fullWidth: Int, fullHeight: Int, ratio: Float): IntArray {
        val z = if (ratio.isFinite() && ratio > 1f) ratio else 1f
        val cropW = (fullWidth / z).toInt().coerceIn(1, fullWidth)
        val cropH = (fullHeight / z).toInt().coerceIn(1, fullHeight)
        return intArrayOf((fullWidth - cropW) / 2, (fullHeight - cropH) / 2, cropW, cropH)
    }

    /** Maps a normalised point in the full frame into the zoomed crop. */
    fun mapPointIntoZoom(x: Float, y: Float, ratio: Float): FloatArray {
        val z = if (ratio.isFinite() && ratio > 1f) ratio else 1f
        val origin = 0.5f - 0.5f / z
        return floatArrayOf((x - origin) * z, (y - origin) * z)
    }
}

/**
 * Fully automatic frame-pipeline quality control. The pipeline budget is
 * one 30fps frame (33ms) for analysis + inference; the controller steps
 * the analysis downscale down when the measured inference EMA exceeds
 * budget and back up when there is sustained headroom. Hysteresis +
 * cooldown stop oscillation; no user setting is involved.
 */
class AdaptiveQualityController(
    private val budgetMs: Float = 33f,
    private val headroomMs: Float = 16f,
    private val cooldownMs: Long = 2_000L
) {
    /** Analysis downscale steps, best quality first. */
    val scales = floatArrayOf(1f, 0.75f, 0.5f)

    var level: Int = 0
        private set

    val scale: Float get() = scales[level]

    private var lastChangeMs: Long = Long.MIN_VALUE / 2
    private var overBudgetStreak = 0
    private var headroomStreak = 0

    /**
     * Feeds one measured inference EMA sample. Returns true when the
     * quality level changed (caller applies [scale] to the analyzer).
     */
    /**
     * Thermal ladder (v1.4.8): headroom >=1.0 steps quality down
     * immediately (throttling imminent), >=0.85 floors at level 1.
     * Recovery still goes through the inference-headroom streak.
     */
    fun onThermalHeadroom(headroom: Float, nowMs: Long): Boolean {
        if (nowMs - lastChangeMs < cooldownMs) return false
        val target = thermalQualityLevel(headroom, level)
        if (target == level) return false
        level = target
        lastChangeMs = nowMs
        overBudgetStreak = 0
        headroomStreak = 0
        return true
    }

    fun onInferenceEma(emaMs: Float, nowMs: Long): Boolean {
        if (!emaMs.isFinite() || emaMs <= 0f) return false
        if (nowMs - lastChangeMs < cooldownMs) return false
        when {
            emaMs > budgetMs -> {
                overBudgetStreak++
                headroomStreak = 0
                if (overBudgetStreak >= 3 && level < scales.lastIndex) {
                    level++
                    overBudgetStreak = 0
                    lastChangeMs = nowMs
                    return true
                }
            }
            emaMs < headroomMs -> {
                headroomStreak++
                overBudgetStreak = 0
                if (headroomStreak >= 10 && level > 0) {
                    level--
                    headroomStreak = 0
                    lastChangeMs = nowMs
                    return true
                }
            }
            else -> {
                overBudgetStreak = 0
                headroomStreak = 0
            }
        }
        return false
    }
}
