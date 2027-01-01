package com.destinedai.livefaceswap

import android.graphics.Bitmap

/**
 * The swap engine boundary.
 *
 * Today the implementation is [FaceSwapOverlayView]: on-device MediaPipe
 * landmark tracking plus a full face-mesh warp with feathered, colour-matched
 * blending — chosen because it runs fast and smooth in real time on ordinary
 * phones, fully offline.
 *
 * Keeping the engine behind this interface means a future neural identity-swap
 * backend (for example an ONNX model, if one becomes available with a suitable
 * licence and phone-friendly performance) can slot in without changing the
 * camera, photo-upload or UI code.
 */
interface FaceSwapEngine {

    /** True once an uploaded face has been recognised and locked in. */
    val hasSource: Boolean

    /** Whether the swap is currently shown. */
    var swapEnabled: Boolean

    /**
     * Locks in the uploaded photo: [bitmap] plus its recognised landmarks
     * (flat normalised x,y pairs) and the face region's [averageColor].
     */
    fun setSource(bitmap: Bitmap, landmarks: FloatArray, averageColor: Int)

    /**
     * Locks in a photo whose face could not be recognised, with approximate
     * centred alignment, so the swap still happens instead of dead-ending.
     */
    fun setSourceFallback(bitmap: Bitmap, averageColor: Int)

    /**
     * Feeds the latest camera-face landmarks (flat normalised x,y pairs), or
     * null when no face is seen. [frameWidth]/[frameHeight] describe the
     * upright analysis frame the landmarks came from.
     */
    fun updateTarget(landmarks: FloatArray?, frameWidth: Int, frameHeight: Int)

    /** Supplies the camera face area's average colour for colour matching. */
    fun updateCameraAverageColor(color: Int)

    /** Live skin colour statistics for automatic Reinhard colour transfer. */
    fun updateLiveColourStats(stats: ColourStats) {}

    /** Source skin colour statistics from the uploaded photo. */
    fun setSourceColourStats(stats: ColourStats?) {}

    /**
     * Source hair layer: matted hair bitmap plus its anchor rectangle in
     * normalised source-photo coordinates (left, top, width, height), drawn
     * anchored to the live head with spring sway so hair stays alive.
     */
    fun setHairLayer(bitmap: Bitmap?, anchorRect: FloatArray?) {}

    /** Clears tracking so the mesh re-locks cleanly (e.g. camera flip). */
    fun resetTracking()
}
