package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Draws the uploaded face, warped onto the live camera face.
 *
 * How it works:
 *  - The uploaded photo is used as a texture ([BitmapShader]).
 *  - The full MediaPipe face mesh (468 vertices / 898 triangles, including
 *    eyelids, brows, nose and lips) is drawn with [Canvas.drawVertices]:
 *    texture coordinates come from the photo's landmarks, vertex positions
 *    from the camera face's landmarks. Because inner features are part of
 *    the mesh, blinking, talking, smiling and head turns move the swapped
 *    face naturally and in sync.
 *  - Only the face mesh is drawn — camera frames are never copied — which
 *    keeps this fast enough for smooth real-time use.
 *  - Edges are feathered with per-vertex alpha (fully opaque inside the
 *    face, fading to transparent at the oval edge), and a gentle colour
 *    match nudges the photo's tones toward the camera lighting.
 *  - Landmark smoothing is adaptive: heavy smoothing when the face is still
 *    (kills jitter), light smoothing when it moves fast (no lag or
 *    "swimming" behind the real face), and lightest of all on lips/eyelids
 *    so mouth opening and blinking sync immediately.
 *  - The mouth interior is left unmeshed, so her real teeth and tongue show
 *    through inside the swapped lips when she talks.
 *  - Head pose is estimated from landmark geometry. Turning sideways insets
 *    and softens the boundary, culls folded triangles, and fades the swap
 *    out gracefully at extreme profile angles (a frontal photo has no
 *    side-of-face texture to show) instead of stretching a flat mask.
 *
 * All arrays are pre-allocated and reused; the draw path allocates nothing.
 */
class FaceSwapOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs), FaceSwapEngine {

    // Serialises landmark/source/colour mutation (MediaPipe, analyzer and
    // photo threads) against onDraw/meshSnapshot (UI/recorder threads).
    // Without it a draw can read a half-updated mesh or pair a new source
    // bitmap with stale texture coordinates.
    private val stateLock = Any()

    // Source (uploaded photo) state.
    @Volatile private var sourceBitmap: Bitmap? = null
    private var sourceAverageColor: Int = Color.TRANSPARENT
    private val texCoords = FloatArray(FaceMesh.VERTEX_COUNT * 2)

    // Target (camera face) state.
    private val smoothed = FloatArray(FaceMesh.VERTEX_COUNT * 2)
    private var hasTarget = false
    private var imageWidth = 0
    private var imageHeight = 0

    /**
     * Presence/blend state: blends the swap in within a few frames when the
     * face (re)appears and fades it out immediately when the face leaves the
     * frame (phone dropped/tilted down), so no frozen mask is ever left over
     * the body, shoes or background. See [FacePresenceTracker].
     */
    private val presence = FacePresenceTracker()
    private var lastCentroidX = -1f
    private var lastCentroidY = -1f

    // Colour-match scales, also exported in mesh snapshots for recording.
    @Volatile private var colourScaleR = 1f
    @Volatile private var colourScaleG = 1f
    @Volatile private var colourScaleB = 1f
    @Volatile private var colourOffsetR = 0f
    @Volatile private var colourOffsetG = 0f
    @Volatile private var colourOffsetB = 0f

    // Last computed mesh, normalised to the analysis frame, for the video
    // recorder. Guarded by snapshotLock; written in onDraw, read by the
    // recorder thread.
    private val snapshotLock = Any()
    private val snapshotVertices = FloatArray(TOTAL_VERTICES * 2)
    private val snapshotAlphas = FloatArray(TOTAL_VERTICES)
    private val snapshotIndices = ShortArray(FaceMesh.TRIANGLES.size + FaceMesh.FACE_OVAL.size * 12)
    private var snapshotIndexCount = 0
    private var snapshotValid = false
    private var snapshotTimeMs = 0L

    // Reused draw buffers.
    private val vertices = FloatArray(TOTAL_VERTICES * 2)
    private val drawTexCoords = FloatArray(TOTAL_VERTICES * 2)
    private val vertexColors = IntArray(TOTAL_VERTICES)

    // Triangles that survive per-frame culling (mouth hole + flipped faces),
    // rebuilt each frame into this pre-allocated buffer.
    private val activeIndices = ShortArray(FaceMesh.TRIANGLES.size + FaceMesh.FACE_OVAL.size * 12)
    private var activeIndexCount = 0

    // Signed area of each triangle in the source photo, used to detect
    // triangles that fold over when the head turns sideways.
    private val sourceTriangleArea = FloatArray(FaceMesh.TRIANGLES.size / 3)
    private val targetTriangleArea = FloatArray(FaceMesh.TRIANGLES.size / 3)

    // Fallback alignment (photo detection failed on every variant): texture
    // coordinates are derived from the live face template mapped into a
    // centred face-region rectangle of the photo, refined over the first
    // few tracked frames and then locked. See SwapLogic.fallbackTextureCoords.
    private var fallbackPending = false
    private var fallbackRect: FloatArray? = null
    private val fallbackTemplateSum = FloatArray(FaceMesh.VERTEX_COUNT * 2)
    private var fallbackTemplateFrames = 0
    private var lastTargetMs = 0L
    private var lastDrawMs = 0L

    // Triangles entirely inside the inner lips. These are never drawn, so
    // when she opens her mouth her real teeth/tongue show through inside the
    // swapped lips — perfectly in sync, instead of a stretched photo mouth.
    private val isMouthInteriorTriangle = BooleanArray(FaceMesh.TRIANGLES.size / 3).also { flags ->
        for (t in flags.indices) {
            val a = FaceMesh.TRIANGLES[t * 3]
            val b = FaceMesh.TRIANGLES[t * 3 + 1]
            val c = FaceMesh.TRIANGLES[t * 3 + 2]
            flags[t] = a in INNER_LIP_LANDMARKS && b in INNER_LIP_LANDMARKS && c in INNER_LIP_LANDMARKS
        }
    }
    // Triangles with two inner-lip vertices: drawn while the mouth is
    // closed, culled once it opens so swapped lip texture is not stretched
    // across teeth/tongue.
    private val mouthBoundaryVertexCount = IntArray(FaceMesh.TRIANGLES.size / 3).also { counts ->
        for (t in counts.indices) {
            var count = 0
            for (k in 0..2) {
                if (FaceMesh.TRIANGLES[t * 3 + k] in INNER_LIP_LANDMARKS) count++
            }
            counts[t] = count
        }
    }

    // Head-pose estimate and the resulting swap opacity, smoothed over time
    // so turning sideways fades gracefully instead of popping.
    private var poseAlpha = 1f
    private var targetPoseAlpha = 1f
    private var yawAmount = 0f
    // Anti-aliasing is deliberately OFF for the mesh fill: with AA on,
    // adjacent triangles can leave hairline gaps along their shared edges
    // (background bleeding through as faint symmetrical lines across the
    // face). AA off makes the triangulation watertight and invisible;
    // the boundary stays smooth because the feather alpha gradient, not
    // edge AA, softens it. Bitmap filtering stays on for smooth texture.
    private val paint = Paint().apply {
        isAntiAlias = false
        isFilterBitmap = true
    }
    private val isOvalVertex = BooleanArray(FaceMesh.VERTEX_COUNT).also { flags ->
        for (index in FaceMesh.FACE_OVAL) flags[index] = true
    }

    // Camera colour statistics, updated gradually for a stable colour match.
    private var cameraAvgR = -1f
    private var cameraAvgG = -1f
    private var cameraAvgB = -1f

    // Temporal stabilization (One Euro + deadband): no shaking picture at
    // rest, no lag/swimming on head shake. See LandmarkStabilizer.
    private val stabilizer = LandmarkStabilizer(FaceMesh.VERTEX_COUNT)
    private val occlusion = OcclusionTracker()
    private val hairSway = HairSway()
    private var prevCentroidX = -1f
    private var prevCentroidY = -1f
    private var headVelX = 0f
    private var headVelY = 0f

    // Automatic skin-colour transfer statistics (source photo vs live face),
    // temporally smoothed so tone never flickers or pops.
    private var sourceStats: ColourStats? = null
    private var liveStats: ColourStats? = null
    private val colourTransferSmoothed = FloatArray(6) { if (it % 2 == 0) 1f else 0f }

    // v1.4.7 master repair state.
    private class AngleSource(
        val bitmap: Bitmap,
        val tex: FloatArray,
        val shader: BitmapShader
    )
    private val angleSources = mutableMapOf<SourceAngle, AngleSource>()
    private var headPose = HeadPose(0f, 0f, 0f)
    private var liveZ: FloatArray? = null
    private var inferenceMsEma = 0f
    private val distortion = FloatArray(FaceMesh.VERTEX_COUNT)
    private var lightGradient = 0f
    private var grainValue = 0f
    private var mouthSampleR = 0f
    private var mouthSampleG = 0f
    private var mouthSampleB = 0f
    private var liveStdBaseline = -1f
    private var colourOcclusionHoldUntilMs = 0L
    private val baseAlphas = FloatArray(TOTAL_VERTICES)
    private val baseShades = FloatArray(TOTAL_VERTICES) { 1f }
    private val snapshotShades = FloatArray(TOTAL_VERTICES) { 1f }

    // Source hair layer (matted bitmap + normalised anchor rect in photo).
    private var hairBitmap: Bitmap? = null
    private var hairAnchor: FloatArray? = null
    private val hairPaint = Paint().apply { isFilterBitmap = true; isAntiAlias = true }
    // Last hair transform normalised to analysis frame, for recording.
    private var hairCentreNormX = 0f
    private var hairCentreNormY = 0f
    private var hairWidthNorm = 0f
    private var hairHeightNorm = 0f
    private var hairRollSnapshot = 0f
    private var hairAlphaSnapshot = 0f
    private val hairMatrix = Matrix()
    private val shadowPaint = Paint().apply { isAntiAlias = true }
    private val shadowRect = RectF()

    @Volatile
    override var swapEnabled: Boolean = true
        set(value) {
            synchronized(stateLock) {
                field = value
                if (!value) synchronized(snapshotLock) { snapshotValid = false }
            }
            postInvalidate()
        }

    override val hasSource: Boolean get() = sourceBitmap != null

    /**
     * Sets the uploaded photo and its recognised landmarks.
     * [landmarks] is a flat array of normalised x,y pairs.
     * [averageColor] is the average colour of the face region in the photo,
     * used for colour matching against the camera lighting.
     */
    override fun setSource(bitmap: Bitmap, landmarks: FloatArray, averageColor: Int) {
        synchronized(stateLock) {
            synchronized(snapshotLock) { snapshotValid = false }
            sourceBitmap = bitmap
            sourceAverageColor = averageColor
            val count = min(FaceMesh.VERTEX_COUNT, landmarks.size / 2)
            for (i in 0 until count) {
                texCoords[i * 2] = landmarks[i * 2] * bitmap.width
                texCoords[i * 2 + 1] = landmarks[i * 2 + 1] * bitmap.height
            }
            fallbackPending = false
            fallbackRect = null
            // New front photo = new identity: stale angle photos cleared.
            angleSources.clear()
            angleSources[SourceAngle.FRONT] = AngleSource(
                bitmap, texCoords.copyOf(),
                BitmapShader(bitmap, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
            )
            recomputeSourceAreas()
            paint.shader = BitmapShader(bitmap, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
            updateColourFilter()
            // Blend in fast after upload instead of popping on at full opacity.
            presence.reset()
            if (hasTarget) presence.onFaceSeen(SystemClock.uptimeMillis())
            postInvalidate()
        }
    }

    /**
     * Locks in a photo whose face could not be recognised, using approximate
     * centred alignment instead of rejecting it. Texture coordinates are
     * built from the live face template as soon as tracking is available
     * (immediately if a face is already tracked) and refined over the first
     * few frames. The swap still happens; alignment is approximate.
     */
    override fun setSourceFallback(bitmap: Bitmap, averageColor: Int) {
        synchronized(stateLock) {
            synchronized(snapshotLock) { snapshotValid = false }
            sourceBitmap = bitmap
            sourceAverageColor = averageColor
            fallbackRect = fallbackFaceRect(bitmap.width, bitmap.height)
            angleSources.clear()
            fallbackPending = true
            fallbackTemplateFrames = 0
            fallbackTemplateSum.fill(0f)
            paint.shader = BitmapShader(bitmap, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
            updateColourFilter()
            presence.reset()
            if (hasTarget) {
                accumulateFallbackTemplate()
                presence.onFaceSeen(SystemClock.uptimeMillis())
            }
            postInvalidate()
        }
    }

    private fun recomputeSourceAreas() {
        for (t in sourceTriangleArea.indices) {
            val a = FaceMesh.TRIANGLES[t * 3]
            val b = FaceMesh.TRIANGLES[t * 3 + 1]
            val c = FaceMesh.TRIANGLES[t * 3 + 2]
            sourceTriangleArea[t] = signedArea(
                texCoords[a * 2], texCoords[a * 2 + 1],
                texCoords[b * 2], texCoords[b * 2 + 1],
                texCoords[c * 2], texCoords[c * 2 + 1]
            )
        }
    }

    /** Builds fallback texture coordinates from the averaged live template. */
    private fun accumulateFallbackTemplate() {
        val bitmap = sourceBitmap ?: return
        val rect = fallbackRect ?: return
        if (!fallbackPending) return
        for (i in fallbackTemplateSum.indices) fallbackTemplateSum[i] += smoothed[i]
        fallbackTemplateFrames++
        val template = FloatArray(fallbackTemplateSum.size) {
            fallbackTemplateSum[it] / fallbackTemplateFrames
        }
        val uv = fallbackTextureCoords(template, rect[0], rect[1], rect[2], rect[3])
        for (i in 0 until FaceMesh.VERTEX_COUNT) {
            texCoords[i * 2] = uv[i * 2] * bitmap.width
            texCoords[i * 2 + 1] = uv[i * 2 + 1] * bitmap.height
        }
        recomputeSourceAreas()
        if (fallbackTemplateFrames >= FALLBACK_TEMPLATE_FRAMES) fallbackPending = false
    }

    /** Clears tracking (e.g. after flipping the camera) so the mesh re-locks cleanly. */
    override fun resetTracking() {
        synchronized(stateLock) {
            hasTarget = false
            presence.reset()
            occlusion.reset()
            hairSway.reset()
            prevCentroidX = -1f
            prevCentroidY = -1f
            headVelX = 0f
            headVelY = 0f
            lastCentroidX = -1f
            lastCentroidY = -1f
            synchronized(snapshotLock) { snapshotValid = false }
            postInvalidate()
        }
    }

    /**
     * Feeds the latest camera-face landmarks (flat normalised x,y pairs), or
     * null when no face is currently seen. [frameWidth]/[frameHeight] are the
     * dimensions of the upright analysis frame the landmarks came from.
     */
    override fun updateTarget(landmarks: FloatArray?, frameWidth: Int, frameHeight: Int) {
        updateTargetWithPose(landmarks, null, null, frameWidth, frameHeight, inferenceMsEma)
    }

    override fun updateTargetWithPose(
        landmarks: FloatArray?,
        zDepths: FloatArray?,
        transformMatrix: FloatArray?,
        frameWidth: Int,
        frameHeight: Int,
        inferenceMs: Float
    ) {
        synchronized(stateLock) {
            val now = SystemClock.uptimeMillis()
            if (landmarks == null || frameWidth <= 0 || frameHeight <= 0) {
                // Face left the frame (phone dropped/tilted down, turned away…).
                // Fade out immediately — never leave a frozen mask behind.
                presence.onFaceLost(now)
                if (presence.isFullyHidden) {
                    hasTarget = false
                    // The recorder must not keep drawing the last mesh over
                    // the background once the face is gone.
                    synchronized(snapshotLock) { snapshotValid = false }
                }
                postInvalidate()
                return
            }
            imageWidth = frameWidth
            imageHeight = frameHeight
            if (inferenceMs > 0f) inferenceMsEma = inferenceMs
            liveZ = zDepths?.copyOf()
            headPose = fusePose(
                poseFromLandmarks(landmarks, zDepths),
                poseMagnitudesFromMatrix(transformMatrix)
            )
            val reacquired = presence.onFaceSeen(now)

            val count = min(FaceMesh.VERTEX_COUNT, landmarks.size / 2)
            // Centroid of the incoming face, to detect teleports (phone whipped
            // back up to a completely different position).
            var cx = 0f
            var cy = 0f
            var samples = 0
            var i = 0
            while (i < count) {
                cx += landmarks[i * 2]
                cy += landmarks[i * 2 + 1]
                samples++
                i += 16
            }
            if (samples > 0) { cx /= samples; cy /= samples }
            val jumped = lastCentroidX >= 0f &&
                hypot(cx - lastCentroidX, cy - lastCentroidY) >
                FacePresenceTracker.SNAP_JUMP_DISTANCE
            lastCentroidX = cx
            lastCentroidY = cy

            val dtMs = if (lastTargetMs > 0L) now - lastTargetMs else 33L
            if (!hasTarget || reacquired || jumped) {
                // (Re)acquisition: snap straight to the face at its new position,
                // no smoothing drag from wherever it used to be. The presence
                // ramp blends opacity in over the next few frames.
                System.arraycopy(landmarks, 0, smoothed, 0, count * 2)
                stabilizer.reset(landmarks, count)
                occlusion.reset()
                hasTarget = true
                updatePoseEstimate()
                poseAlpha = targetPoseAlpha
            } else {
                // Raw jitter magnitude (occlusion signature + diagnostics).
                var jitter = 0f
                var jitterSamples = 0
                var j = 0
                while (j < count) {
                    jitter += abs(landmarks[j * 2] - smoothed[j * 2]) +
                        abs(landmarks[j * 2 + 1] - smoothed[j * 2 + 1])
                    jitterSamples++
                    j += 8
                }
                jitter /= max(1, jitterSamples)
                val occluded = occlusion.onFrame(landmarks, jitter, dtMs) ||
                    now < colourOcclusionHoldUntilMs
                for (vi in 0 until count) {
                    distortion[vi] = hypot(
                        landmarks[vi * 2] - smoothed[vi * 2],
                        landmarks[vi * 2 + 1] - smoothed[vi * 2 + 1]
                    )
                }
                if (!occluded) {
                    // One Euro stabilization: still face = locked solid (no
                    // shaking), fast head shake = follows immediately (no
                    // lag, no floating/swimming behind the head).
                    stabilizer.stabilize(landmarks, smoothed, count, dtMs, isExpressionLandmark)
                    // Predict to display time: cancels inference+filter lag
                    // (ghost double face at close range, v1.4.5 video).
                    stabilizer.predict(smoothed, count, predictionHorizonMs(dtMs, inferenceMsEma))
                    updatePoseEstimate()
                }
                // Occluded (hand over face): hold last good pose and fade via
                // occlusionAlpha instead of painting over the hand.
            }
            // Head velocity for hair sway (centroid motion per second).
            if (prevCentroidX >= 0f && dtMs > 0L) {
                val vx = (cx - prevCentroidX) * 1000f / dtMs
                val vy = (cy - prevCentroidY) * 1000f / dtMs
                headVelX += (vx - headVelX) * 0.35f
                headVelY += (vy - headVelY) * 0.35f
            }
            prevCentroidX = cx
            prevCentroidY = cy
            lastTargetMs = now
            if (fallbackPending) accumulateFallbackTemplate()
            postInvalidate()
        }
    }

    /**
     * Estimates head yaw from landmark geometry: where the nose tip sits
     * between the two cheeks. Frontal is ~0.5; turning sideways pushes it
     * toward one cheek. A frontal photo contains no side-of-face texture, so
     * instead of stretching a flat mask across the side of the head, the swap
     * fades out gracefully at extreme angles and fades back in on return.
     */
    private fun updatePoseEstimate() {
        val leftCheekX = smoothed[234 * 2]
        val rightCheekX = smoothed[454 * 2]
        val noseX = smoothed[1 * 2]
        val span = rightCheekX - leftCheekX
        if (abs(span) < 1e-4f) return
        val ratio = (noseX - leftCheekX) / span
        yawAmount = abs((ratio - 0.5f) * 2f).coerceIn(0f, 1f)
        // Never remove a facial side: even at strong profile the swap stays
        // present (softened), because the user explicitly requires the full
        // face at side angles. Only a gentle softening, never a cut.
        targetPoseAlpha = poseAlphaForYaw(yawAmount)
    }

    private fun signedArea(
        ax: Float, ay: Float, bx: Float, by: Float, cx: Float, cy: Float
    ): Float = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    /**
     * Supplies the average colour of the camera face area. Called a few times
     * per second; values are blended gradually so the colour match never pops.
     */
    override fun updateCameraAverageColor(color: Int) {
        synchronized(stateLock) {
            val r = Color.red(color).toFloat()
            val g = Color.green(color).toFloat()
            val b = Color.blue(color).toFloat()
            if (cameraAvgR < 0f) {
                cameraAvgR = r; cameraAvgG = g; cameraAvgB = b
            } else {
                val blend = 0.15f
                cameraAvgR += (r - cameraAvgR) * blend
                cameraAvgG += (g - cameraAvgG) * blend
                cameraAvgB += (b - cameraAvgB) * blend
            }
            updateColourFilter()
        }
    }

    override fun updateLiveColourStats(stats: ColourStats) {
        synchronized(stateLock) {
            val prev = liveStats
            liveStats = if (prev == null) stats else ColourStats(
                prev.meanR + (stats.meanR - prev.meanR) * 0.12f,
                prev.meanG + (stats.meanG - prev.meanG) * 0.12f,
                prev.meanB + (stats.meanB - prev.meanB) * 0.12f,
                prev.stdR + (stats.stdR - prev.stdR) * 0.12f,
                prev.stdG + (stats.stdG - prev.stdG) * 0.12f,
                prev.stdB + (stats.stdB - prev.stdB) * 0.12f
            )
            val stdNow = (stats.stdR + stats.stdG + stats.stdB) / 3f
            if (liveStdBaseline > 0f && occlusionColourSuspect(stdNow, liveStdBaseline)) {
                colourOcclusionHoldUntilMs = SystemClock.uptimeMillis() + 350L
            } else if (liveStdBaseline <= 0f) {
                liveStdBaseline = stdNow
            } else {
                liveStdBaseline += (stdNow - liveStdBaseline) * 0.05f
            }
            updateColourFilter()
        }
    }

    override fun setSourceColourStats(stats: ColourStats?) {
        synchronized(stateLock) {
            sourceStats = stats
            updateColourFilter()
        }
    }

    override fun setHairLayer(bitmap: Bitmap?, anchorRect: FloatArray?) {
        synchronized(stateLock) {
            synchronized(snapshotLock) { snapshotValid = false }
            hairAlphaSnapshot = 0f
            hairBitmap = bitmap
            hairAnchor = anchorRect?.copyOf()
            hairSway.reset()
            postInvalidate()
        }
    }

    override fun addAngleSource(
        bitmap: Bitmap, landmarks: FloatArray, averageColor: Int, yawDeg: Float
    ) {
        synchronized(stateLock) {
            val angle = classifySourceYaw(yawDeg)
            if (angle == SourceAngle.FRONT) {
                // A frontal angle photo is just a new front photo.
                setSource(bitmap, landmarks, averageColor)
                return
            }
            val tex = FloatArray(FaceMesh.VERTEX_COUNT * 2)
            val count = min(FaceMesh.VERTEX_COUNT, landmarks.size / 2)
            for (i in 0 until count) {
                tex[i * 2] = landmarks[i * 2] * bitmap.width
                tex[i * 2 + 1] = landmarks[i * 2 + 1] * bitmap.height
            }
            angleSources[angle] = AngleSource(
                bitmap, tex,
                BitmapShader(bitmap, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
            )
            postInvalidate()
        }
    }

    override fun setMouthInteriorColor(r: Float, g: Float, b: Float) {
        synchronized(stateLock) {
            mouthSampleR = r; mouthSampleG = g; mouthSampleB = b
        }
    }

    override fun updateDirectionalLight(leftLum: Float, rightLum: Float, noiseStd: Float) {
        synchronized(stateLock) {
            val target = directionalGradient(leftLum, rightLum)
            lightGradient += (target - lightGradient) * 0.20f
            val g = grainAmount(noiseStd)
            grainValue += (g - grainValue) * 0.20f
        }
    }

    private fun updateColourFilter() {
        val src = sourceStats
        val live = liveStats
        if (src != null && live != null) {
            // Automatic skin-colour match: Reinhard mean/std transfer,
            // temporally smoothed so tone glides, never flickers.
            val raw = colourTransfer(src, live)
            // Highlight roll-off per channel (forehead washout guard).
            val rr = highlightRolloff(raw[0], raw[1], src.meanR, src.stdR)
            val gg = highlightRolloff(raw[2], raw[3], src.meanG, src.stdG)
            val bb = highlightRolloff(raw[4], raw[5], src.meanB, src.stdB)
            val target = floatArrayOf(rr[0], rr[1], gg[0], gg[1], bb[0], bb[1])
            for (i in colourTransferSmoothed.indices) {
                val glide = colourTransferSmoothed[i] +
                    (target[i] - colourTransferSmoothed[i]) * 0.18f
                colourTransferSmoothed[i] = colourStepClamp(
                    colourTransferSmoothed[i], glide,
                    if (i % 2 == 0) 0.012f else 2.2f
                )
            }
            val t = colourTransferSmoothed
            colourScaleR = t[0]; colourScaleG = t[2]; colourScaleB = t[4]
            colourOffsetR = t[1]; colourOffsetG = t[3]; colourOffsetB = t[5]
            paint.colorFilter = ColorMatrixColorFilter(
                ColorMatrix(
                    floatArrayOf(
                        t[0], 0f, 0f, 0f, t[1],
                        0f, t[2], 0f, 0f, t[3],
                        0f, 0f, t[4], 0f, t[5],
                        0f, 0f, 0f, 1f, 0f
                    )
                )
            )
            return
        }
        if (sourceAverageColor == Color.TRANSPARENT || cameraAvgR < 0f) {
            paint.colorFilter = null
            colourScaleR = 1f; colourScaleG = 1f; colourScaleB = 1f
            colourOffsetR = 0f; colourOffsetG = 0f; colourOffsetB = 0f
            return
        }
        val srcR = max(1f, Color.red(sourceAverageColor).toFloat())
        val srcG = max(1f, Color.green(sourceAverageColor).toFloat())
        val srcB = max(1f, Color.blue(sourceAverageColor).toFloat())
        // Fallback mean-only nudge until full statistics arrive.
        val scaleR = (cameraAvgR / srcR).coerceIn(0.70f, 1.40f)
        val scaleG = (cameraAvgG / srcG).coerceIn(0.70f, 1.40f)
        val scaleB = (cameraAvgB / srcB).coerceIn(0.70f, 1.40f)
        colourScaleR = scaleR; colourScaleG = scaleG; colourScaleB = scaleB
        colourOffsetR = 0f; colourOffsetG = 0f; colourOffsetB = 0f
        paint.colorFilter = ColorMatrixColorFilter(
            ColorMatrix(
                floatArrayOf(
                    scaleR, 0f, 0f, 0f, 0f,
                    0f, scaleG, 0f, 0f, 0f,
                    0f, 0f, scaleB, 0f, 0f,
                    0f, 0f, 0f, 1f, 0f
                )
            )
        )
    }

    override fun onDraw(canvas: Canvas) {
        synchronized(stateLock) {
            super.onDraw(canvas)
            if (!swapEnabled || sourceBitmap == null || !hasTarget) {
                synchronized(snapshotLock) { snapshotValid = false }
                return
            }
            if (imageWidth <= 0 || imageHeight <= 0 || width == 0 || height == 0) {
                synchronized(snapshotLock) { snapshotValid = false }
                return
            }
            val presenceAlpha = presence.advance(SystemClock.uptimeMillis())
            if (presenceAlpha <= 0f) {
                if (presence.isFullyHidden) hasTarget = false
                synchronized(snapshotLock) { snapshotValid = false }
                return
            }
            // Keep redrawing while a blend/fade ramp is still running, even if
            // no new landmarks arrive (e.g. face gone, fading out over shoes).
            // Also schedule one watchdog redraw after the stall timeout so a
            // frozen mask fades if inference stops without a null result.
            if (presenceAlpha < 1f || !presence.facePresent) {
                postInvalidateDelayed(16L)
            } else if (lastTargetMs > 0L) {
                val staleMs = SystemClock.uptimeMillis() - lastTargetMs
                if (staleMs < WATCHDOG_REDRAW_MS) {
                    postInvalidateDelayed(WATCHDOG_REDRAW_MS - staleMs)
                }
            }

            // Map normalised landmarks to view pixels using the same FILL_CENTER
            // crop the PreviewView applies, so the mesh sits exactly on the face.
            val scale = max(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
            val offsetX = (width - imageWidth * scale) / 2f
            val offsetY = (height - imageHeight * scale) / 2f

            // Face centroid + average oval radius, for edge feathering.
            var centroidX = 0f
            var centroidY = 0f
            for (index in FaceMesh.FACE_OVAL) {
                centroidX += smoothed[index * 2] * imageWidth * scale + offsetX
                centroidY += smoothed[index * 2 + 1] * imageHeight * scale + offsetY
            }
            centroidX /= FaceMesh.FACE_OVAL.size
            centroidY /= FaceMesh.FACE_OVAL.size
            // Ellipse semi-axes of the oval. Feathering by plain radial distance
            // leaves the cheek edges fully opaque (the face is taller than it is
            // wide, so side vertices sit well inside the average radius) — a
            // hard mask edge at the cheeks. Elliptical distance feathers every
            // side of the boundary evenly.
            var ovalRx = 1f
            var ovalRy = 1f
            for (index in FaceMesh.FACE_OVAL) {
                val x = smoothed[index * 2] * imageWidth * scale + offsetX
                val y = smoothed[index * 2 + 1] * imageHeight * scale + offsetY
                ovalRx = max(ovalRx, abs(x - centroidX))
                ovalRy = max(ovalRy, abs(y - centroidY))
            }

            // Ease opacity toward the pose target so fades are smooth both ways.
            val drawNow = SystemClock.uptimeMillis()
            val drawDt = if (lastDrawMs > 0L) drawNow - lastDrawMs else 33L
            lastDrawMs = drawNow
            poseAlpha += (targetPoseAlpha - poseAlpha) * smoothingAlpha(0.25f, drawDt)
            if (poseAlpha < 0.01f) {
                synchronized(snapshotLock) { snapshotValid = false }
                return
            }

            // Pose-aware boundary: frontal, the mesh expands slightly past the
            // oval so the feather covers the join. As the head turns, the
            // boundary insets from the silhouette and the feather widens, so
            // there is never a hard mask edge against the side of the head.
            // Full opaque coverage to/past the oval; feather in a synthetic
            // border ring OUTSIDE the face (v1.4.6). Elliptical feather +
            // transparent oval (v1.4.5) cut diagonal cheek/jaw coverage.
            // v1.4.7: asymmetric coverage (forehead/chin barely move),
            // pose-aware skull warp, directional shade, per-vertex
            // occlusion/lip/side alpha. Interior anchors undisplaced.
            val opennessNow = mouthOpenness(smoothed, imageWidth, imageHeight)
            val lipAlpha = lipFeatherAlpha(opennessNow)
            val zArr = liveZ
            val zNose = zArr?.getOrNull(1) ?: 0f
            val zEar = if (zArr != null && zArr.size > 454) {
                (zArr[234] + zArr[454]) / 2f
            } else 0f
            for (i in 0 until FaceMesh.VERTEX_COUNT) {
                val rawX = smoothed[i * 2] * imageWidth * scale + offsetX
                val rawY = smoothed[i * 2 + 1] * imageHeight * scale + offsetY
                val ex0 = (rawX - centroidX) / ovalRx
                val ey0 = (rawY - centroidY) / ovalRy
                val ratio0 = hypot(ex0, ey0)
                val dirY = if (ratio0 > 1e-4f) ey0 / ratio0 else 0f
                val disp = coverageDisplacementV147(ratio0, dirY, yawAmount)
                val depth = if (zArr != null && i < zArr.size) {
                    normalisedDepth(zArr[i], zNose, zEar)
                } else 0f
                val warp = poseWarpOffset(ex0, ey0, depth, headPose)
                vertices[i * 2] = centroidX + (rawX - centroidX) * disp + warp[0] * ovalRx
                vertices[i * 2 + 1] = centroidY + (rawY - centroidY) * disp + warp[1] * ovalRy
                drawTexCoords[i * 2] = texCoords[i * 2]
                drawTexCoords[i * 2 + 1] = texCoords[i * 2 + 1]
                var alphaF = combinedSwapAlpha(1f, poseAlpha, presenceAlpha, 1f) *
                    occlusionVertexAlpha(distortion[i], occlusion.occlusionAlpha) *
                    sideSuppressionAlpha(ex0, headPose)
                if (i in INNER_LIP_LANDMARKS) alphaF *= lipAlpha
                baseAlphas[i] = alphaF.coerceIn(0f, 1f)
                baseShades[i] = vertexShade(ex0, lightGradient)
                val shade = (255f * baseShades[i]).toInt().coerceIn(0, 255)
                vertexColors[i] = Color.argb(
                    (baseAlphas[i] * 255f).toInt().coerceIn(0, 255), shade, shade, shade
                )
            }
            // Border rings from the UNDISPLACED oval (v1.4.6 duplicated the
            // displaced oval and scaled again: 1.224x, forehead smear
            // 0.054 normalised = floating overlay). Asymmetric extension,
            // total top <=0.02 normalised, live-skin tinted feather.
            val live = liveStats
            val tint = if (live != null) {
                edgeRingTint(live.meanR, live.meanG, live.meanB, 0.8f)
            } else floatArrayOf(255f, 255f, 255f)
            val normToPx = imageHeight * scale
            for (k in FaceMesh.FACE_OVAL.indices) {
                val src = FaceMesh.FACE_OVAL[k]
                val ox = smoothed[src * 2] * imageWidth * scale + offsetX
                val oy = smoothed[src * 2 + 1] * imageHeight * scale + offsetY
                var dx = ox - centroidX
                var dy = oy - centroidY
                val len = max(1f, hypot(dx, dy))
                dx /= len; dy /= len
                val extPx = borderExtensionNorm(dy, yawAmount) * normToPx
                val mid = FaceMesh.VERTEX_COUNT + k
                val outer = FaceMesh.VERTEX_COUNT + 36 + k
                vertices[mid * 2] = ox + dx * extPx * 0.45f
                vertices[mid * 2 + 1] = oy + dy * extPx * 0.45f
                vertices[outer * 2] = ox + dx * extPx
                vertices[outer * 2 + 1] = oy + dy * extPx
                drawTexCoords[mid * 2] = texCoords[src * 2]
                drawTexCoords[mid * 2 + 1] = texCoords[src * 2 + 1]
                drawTexCoords[outer * 2] = texCoords[src * 2]
                drawTexCoords[outer * 2 + 1] = texCoords[src * 2 + 1]
                baseAlphas[mid] = baseAlphas[src] * 0.45f
                baseAlphas[outer] = 0f
                baseShades[mid] = baseShades[src]
                baseShades[outer] = baseShades[src]
                vertexColors[mid] = Color.argb(
                    (baseAlphas[mid] * 255f).toInt().coerceIn(0, 255),
                    tint[0].toInt().coerceIn(0, 255),
                    tint[1].toInt().coerceIn(0, 255),
                    tint[2].toInt().coerceIn(0, 255)
                )
                vertexColors[outer] = Color.argb(
                    0,
                    tint[0].toInt().coerceIn(0, 255),
                    tint[1].toInt().coerceIn(0, 255),
                    tint[2].toInt().coerceIn(0, 255)
                )
            }

            // Cull the mouth interior (real mouth shows through) and any
            // triangle that has folded over while turning (signed area flipped
            // versus the source photo), which would otherwise smear texture.
            // Front-camera landmarks are mirrored, source-photo landmarks are
            // not: every triangle's winding flips. Cull only triangles folded
            // relative to the frame's overall orientation, never the whole mesh.
            for (t in targetTriangleArea.indices) {
                val a = FaceMesh.TRIANGLES[t * 3]
                val b = FaceMesh.TRIANGLES[t * 3 + 1]
                val c = FaceMesh.TRIANGLES[t * 3 + 2]
                targetTriangleArea[t] = signedArea(
                    vertices[a * 2], vertices[a * 2 + 1],
                    vertices[b * 2], vertices[b * 2 + 1],
                    vertices[c * 2], vertices[c * 2 + 1]
                )
            }
            val globalFlip = meshOrientationFlipped(sourceTriangleArea, targetTriangleArea)
            val mouthOpen = mouthInteriorShouldCull(mouthOpenness(smoothed, imageWidth, imageHeight))
            // Expected target area scale: (target oval width / source oval
            // width)^2, so fold/stretch decisions compare like-for-like.
            var srcMinX = Float.MAX_VALUE; var srcMaxX = -Float.MAX_VALUE
            for (index in FaceMesh.FACE_OVAL) {
                srcMinX = min(srcMinX, texCoords[index * 2])
                srcMaxX = max(srcMaxX, texCoords[index * 2])
            }
            val srcOvalWidth = max(1f, srcMaxX - srcMinX)
            val areaScale = (ovalRx * 2f / srcOvalWidth).let { it * it }
            activeIndexCount = 0
            for (t in sourceTriangleArea.indices) {
                if (mouthOpen && isMouthInteriorTriangle[t]) continue // filled unless wide open
                if (mouthOpen && mouthBoundaryVertexCount[t] >= 2) continue
                if (!triangleShouldDrawV2(
                        sourceTriangleArea[t], targetTriangleArea[t], globalFlip,
                        kotlin.math.abs(sourceTriangleArea[t]) * areaScale
                    )
                ) continue
                activeIndices[activeIndexCount++] = FaceMesh.TRIANGLES[t * 3].toShort()
                activeIndices[activeIndexCount++] = FaceMesh.TRIANGLES[t * 3 + 1].toShort()
                activeIndices[activeIndexCount++] = FaceMesh.TRIANGLES[t * 3 + 2].toShort()
            }
            // Border feather strips (oval -> tinted mid ring -> outer).
            for (k in FaceMesh.FACE_OVAL.indices) {
                val next = (k + 1) % FaceMesh.FACE_OVAL.size
                val o0 = FaceMesh.FACE_OVAL[k]
                val o1 = FaceMesh.FACE_OVAL[next]
                val m0 = FaceMesh.VERTEX_COUNT + k
                val m1 = FaceMesh.VERTEX_COUNT + next
                val b0 = FaceMesh.VERTEX_COUNT + 36 + k
                val b1 = FaceMesh.VERTEX_COUNT + 36 + next
                activeIndices[activeIndexCount++] = o0.toShort()
                activeIndices[activeIndexCount++] = o1.toShort()
                activeIndices[activeIndexCount++] = m0.toShort()
                activeIndices[activeIndexCount++] = o1.toShort()
                activeIndices[activeIndexCount++] = m1.toShort()
                activeIndices[activeIndexCount++] = m0.toShort()
                activeIndices[activeIndexCount++] = m0.toShort()
                activeIndices[activeIndexCount++] = m1.toShort()
                activeIndices[activeIndexCount++] = b0.toShort()
                activeIndices[activeIndexCount++] = m1.toShort()
                activeIndices[activeIndexCount++] = b1.toShort()
                activeIndices[activeIndexCount++] = b0.toShort()
            }
            if (activeIndexCount == 0) {
                synchronized(snapshotLock) { snapshotValid = false }
                return
            }

            // Publish a normalised snapshot for the video recorder, so the
            // recorded mesh is exactly the mesh shown on screen.
            synchronized(snapshotLock) {
                val invW = 1f / (imageWidth * scale)
                val invH = 1f / (imageHeight * scale)
                for (i in 0 until TOTAL_VERTICES) {
                    snapshotVertices[i * 2] = (vertices[i * 2] - offsetX) * invW
                    snapshotVertices[i * 2 + 1] = (vertices[i * 2 + 1] - offsetY) * invH
                    snapshotAlphas[i] = baseAlphas[i]
                    snapshotShades[i] = baseShades[i]
                }
                System.arraycopy(activeIndices, 0, snapshotIndices, 0, activeIndexCount)
                snapshotIndexCount = activeIndexCount
                snapshotValid = true
                snapshotTimeMs = SystemClock.uptimeMillis()
            }

            // Contact shading: soft shadow under the jaw/oval so the swapped
            // face sits ON the head instead of floating over it.
            drawContactShadow(canvas, centroidX, centroidY, ovalRx, ovalRy,
                poseAlpha * presenceAlpha * occlusion.occlusionAlpha)
            // Hair layer behind/above the mesh, anchored to the head with
            // spring sway — alive, never static.
            drawHairLayer(canvas, scale, offsetX, offsetY, drawDt,
                poseAlpha * presenceAlpha * occlusion.occlusionAlpha)

            // Mouth interior fill: dark source-mouth tone under the mesh so
            // no grey hole can show between lip triangles at any openness.
            drawMouthFill(canvas, scale, offsetX, offsetY,
                poseAlpha * presenceAlpha * occlusion.occlusionAlpha)
            // Chunked drawVertices: several smaller indexed draws instead of
            // one 898-triangle call. Some GPU tile rasterizers clip/corrupt
            // a single large indexed vertex draw (phone proof: hard
            // half-face seam); chunking keeps every region rasterized.
            // Multi-angle: cross-blend nearest source photos by live yaw
            // (single photo = one pass, weight 1). Chunked draws keep
            // every region rasterized (half-face GPU tile fix retained).
            val weights = if (angleSources.isEmpty()) {
                mapOf(SourceAngle.FRONT to 1f)
            } else {
                sourceWeights(headPose.yawDeg, angleSources.keys)
            }
            val chunkIndices = (activeIndexCount / DRAW_CHUNKS).let {
                max(3, it - it % 3)
            }
            for ((angle, weight) in weights.entries.sortedBy { it.value }) {
                if (weight < 0.02f) continue
                val src = angleSources[angle]
                if (src != null) {
                    paint.shader = src.shader
                    System.arraycopy(src.tex, 0, drawTexCoords, 0, src.tex.size)
                    for (k in FaceMesh.FACE_OVAL.indices) {
                        val o = FaceMesh.FACE_OVAL[k]
                        val mid = FaceMesh.VERTEX_COUNT + k
                        val outer = FaceMesh.VERTEX_COUNT + 36 + k
                        drawTexCoords[mid * 2] = src.tex[o * 2]
                        drawTexCoords[mid * 2 + 1] = src.tex[o * 2 + 1]
                        drawTexCoords[outer * 2] = src.tex[o * 2]
                        drawTexCoords[outer * 2 + 1] = src.tex[o * 2 + 1]
                    }
                }
                if (weight < 0.999f) {
                    for (i in 0 until TOTAL_VERTICES) {
                        val c = vertexColors[i]
                        vertexColors[i] = Color.argb(
                            (baseAlphas[i] * weight * 255f).toInt().coerceIn(0, 255),
                            Color.red(c), Color.green(c), Color.blue(c)
                        )
                    }
                }
                var indexOffset = 0
                while (indexOffset < activeIndexCount) {
                    val count = min(chunkIndices, activeIndexCount - indexOffset)
                    canvas.drawVertices(
                        Canvas.VertexMode.TRIANGLES,
                        TOTAL_VERTICES,
                        vertices, 0,
                        drawTexCoords, 0,
                        vertexColors, 0,
                        activeIndices, indexOffset,
                        count,
                        paint
                    )
                    indexOffset += count
                }
                // Restore full-alpha colours for the next pass/snapshot.
                if (weight < 0.999f) {
                    for (i in 0 until TOTAL_VERTICES) {
                        val c = vertexColors[i]
                        vertexColors[i] = Color.argb(
                            (baseAlphas[i] * 255f).toInt().coerceIn(0, 255),
                            Color.red(c), Color.green(c), Color.blue(c)
                        )
                    }
                }
            }
            // Dominant source texcoords for the recording snapshot.
            val dominant = dominantSource(headPose.yawDeg, angleSources.keys)
            val domSrc = dominant?.let { angleSources[it] }
            if (domSrc != null) {
                paint.shader = domSrc.shader
                System.arraycopy(domSrc.tex, 0, drawTexCoords, 0, domSrc.tex.size)
                for (k in FaceMesh.FACE_OVAL.indices) {
                    val o = FaceMesh.FACE_OVAL[k]
                    val mid = FaceMesh.VERTEX_COUNT + k
                    val outer = FaceMesh.VERTEX_COUNT + 36 + k
                    drawTexCoords[mid * 2] = domSrc.tex[o * 2]
                    drawTexCoords[mid * 2 + 1] = domSrc.tex[o * 2 + 1]
                    drawTexCoords[outer * 2] = domSrc.tex[o * 2]
                    drawTexCoords[outer * 2 + 1] = domSrc.tex[o * 2 + 1]
                }
            }
        }
    }

    private val mouthPath = android.graphics.Path()
    private val mouthPaint = Paint().apply { isAntiAlias = true }
    private fun drawMouthFill(canvas: Canvas, scale: Float, offsetX: Float, offsetY: Float, alpha: Float) {
        if (alpha <= 0.01f) return
        mouthPath.reset()
        var first = true
        for (index in INNER_LIP_RING) {
            val x = smoothed[index * 2] * imageWidth * scale + offsetX
            val y = smoothed[index * 2 + 1] * imageHeight * scale + offsetY
            if (first) { mouthPath.moveTo(x, y); first = false } else mouthPath.lineTo(x, y)
        }
        mouthPath.close()
        val mc = mouthFillColour(mouthSampleR, mouthSampleG, mouthSampleB)
        mouthPaint.color = Color.argb(
            (235f * alpha).toInt().coerceIn(0, 255),
            mc[0].toInt(), mc[1].toInt(), mc[2].toInt()
        )
        canvas.drawPath(mouthPath, mouthPaint)
    }

    private fun drawContactShadow(
        canvas: Canvas, cx: Float, cy: Float, rx: Float, ry: Float, alpha: Float
    ) {
        if (alpha <= 0.01f) return
        val shadowCy = cy + ry * 0.16f
        shadowRect.set(cx - rx * 1.04f, shadowCy - ry * 1.02f, cx + rx * 1.04f, shadowCy + ry * 1.02f)
        shadowPaint.shader = RadialGradient(
            cx, shadowCy, max(rx, ry) * 1.05f,
            Color.argb((28f * alpha).toInt().coerceIn(0, 255), 20, 12, 8),
            Color.TRANSPARENT,
            Shader.TileMode.CLAMP
        )
        canvas.drawOval(shadowRect, shadowPaint)
        shadowPaint.shader = null
    }

    /**
     * Draws the source hair matte anchored to the live head: forehead/temple
     * landmarks set position, eye-line sets roll, face width sets scale, and
     * a spring adds lag/sway from head velocity so hair shakes alive.
     */
    private fun drawHairLayer(
        canvas: Canvas, scale: Float, offsetX: Float, offsetY: Float,
        dtMs: Long, alpha: Float
    ) {
        val hair = hairBitmap ?: return
        val anchor = hairAnchor ?: return
        if (alpha <= 0.01f || hair.isRecycled) return
        fun vx(index: Int) = smoothed[index * 2] * imageWidth * scale + offsetX
        fun vy(index: Int) = smoothed[index * 2 + 1] * imageHeight * scale + offsetY
        val leftTempleX = vx(234); val leftTempleY = vy(234)
        val rightTempleX = vx(454); val rightTempleY = vy(454)
        val foreheadX = vx(10); val foreheadY = vy(10)
        val chinY = vy(152)
        val faceWidth = max(1f, hypot(rightTempleX - leftTempleX, rightTempleY - leftTempleY))
        val faceHeight = max(1f, chinY - foreheadY)
        val rollDeg = Math.toDegrees(
            kotlin.math.atan2(
                (rightTempleY - leftTempleY).toDouble(),
                (rightTempleX - leftTempleX).toDouble()
            )
        ).toFloat()
        hairSway.update(headVelX, headVelY, rollDeg, dtMs)
        // Anchor rect is in normalised photo coords; its width relative to
        // the source face width tells us how wide hair is vs the face.
        val sourceFaceFrac = if (anchor.size > 4 && anchor[4] > 0.05f) anchor[4]
            else SOURCE_FACE_WIDTH_FRAC
        val hairWidthPx = faceWidth * (anchor[2] / sourceFaceFrac)
            .coerceIn(1.20f, 1.85f)
        val hairHeightPx = hairWidthPx * hair.height / max(1, hair.width)
        val centreX = foreheadX + hairSway.offsetX * faceWidth
        // Hair sits above the forehead, overlapping the top of the oval so
        // there is no gap; sway adds vertical lag.
        // Rect bottom never below forehead + 0.18 face heights: hair must
        // not cover the eyes even if the matte is imperfect.
        val centreY = min(
            foreheadY - hairHeightPx * 0.30f + hairSway.offsetY * faceHeight,
            foreheadY + faceHeight * 0.18f - hairHeightPx / 2f
        )
        hairMatrix.reset()
        hairMatrix.postScale(
            hairWidthPx / max(1, hair.width),
            hairHeightPx / max(1, hair.height)
        )
        hairMatrix.postTranslate(centreX - hairWidthPx / 2f, centreY - hairHeightPx / 2f)
        hairMatrix.postRotate(hairSway.rollDeg, centreX, centreY)
        hairPaint.alpha = (225f * alpha).toInt().coerceIn(0, 255)
        canvas.drawBitmap(hair, hairMatrix, hairPaint)
        hairCentreNormX = (centreX - offsetX) / (imageWidth * scale)
        hairCentreNormY = (centreY - offsetY) / (imageHeight * scale)
        hairWidthNorm = hairWidthPx / (imageWidth * scale)
        hairHeightNorm = hairHeightPx / (imageHeight * scale)
        hairRollSnapshot = hairSway.rollDeg
        hairAlphaSnapshot = alpha
    }

    /**
     * A copy of the mesh currently on screen, for video recording.
     * Vertices are normalised to the analysis frame (0..1), alphas already
     * include feathering, pose fade and presence blend. Null when no swap
     * is visible (no source, swap off, or face fully faded out).
     */
    fun meshSnapshot(): MeshSnapshot? {
        synchronized(stateLock) {
            val dominant = dominantSource(headPose.yawDeg, angleSources.keys)
            val bitmap = dominant?.let { angleSources[it]?.bitmap } ?: sourceBitmap
                ?: return null
            if (!swapEnabled) return null
            synchronized(snapshotLock) {
                if (!snapshotValid || snapshotIndexCount == 0) return null
                // A stale snapshot would draw a frozen mask into the recording
                // after tracking/drawing stopped; refuse anything old.
                if (SystemClock.uptimeMillis() - snapshotTimeMs > SNAPSHOT_MAX_AGE_MS) return null
                val tex = FloatArray(TOTAL_VERTICES * 2)
                val invW = 1f / bitmap.width
                val invH = 1f / bitmap.height
                for (i in tex.indices step 2) {
                    tex[i] = drawTexCoords[i] * invW
                    tex[i + 1] = drawTexCoords[i + 1] * invH
                }
                return MeshSnapshot(
                    sourceBitmap = bitmap,
                    vertices = snapshotVertices.copyOf(),
                    texCoords = tex,
                    alphas = snapshotAlphas.copyOf(),
                    indices = snapshotIndices.copyOf(snapshotIndexCount),
                    colourScaleR = colourScaleR,
                    colourScaleG = colourScaleG,
                    colourScaleB = colourScaleB,
                    colourOffsetR = colourOffsetR,
                    colourOffsetG = colourOffsetG,
                    colourOffsetB = colourOffsetB,
                    hairBitmap = hairBitmap,
                    hairCentreX = hairCentreNormX,
                    hairCentreY = hairCentreNormY,
                    hairWidth = hairWidthNorm,
                    hairHeight = hairHeightNorm,
                    hairRollDeg = hairRollSnapshot,
                    hairAlpha = hairAlphaSnapshot,
                    shades = snapshotShades.copyOf(),
                    grain = grainValue
                )
            }
        }
    }

    companion object {
        private const val FALLBACK_TEMPLATE_FRAMES = 12
        private const val DRAW_CHUNKS = 8
        /** Assumed source face width fraction of photo for hair scaling. */
        private const val SOURCE_FACE_WIDTH_FRAC = 0.52f
        private const val SNAPSHOT_MAX_AGE_MS = 200L
        private const val WATCHDOG_REDRAW_MS = 260L
        private const val TOTAL_VERTICES = FaceMesh.VERTEX_COUNT + 72

        /** Expression landmarks take at least this much of each new frame. */
        private const val EXPRESSION_ALPHA = 0.90f


        /** Inner-lip ring: triangles inside it are left unmeshed (see above). */
        private val INNER_LIP_RING: IntArray = intArrayOf(
            78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
            308, 324, 318, 402, 317, 14, 87, 178, 88, 95
        )
        private val INNER_LIP_LANDMARKS: Set<Int> = setOf(
            78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
            308, 324, 318, 402, 317, 14, 87, 178, 88, 95
        )

        /** Lips, eyelids and brows — smoothed lightly for instant sync. */
        private val isExpressionLandmark = BooleanArray(FaceMesh.VERTEX_COUNT).also { flags ->
            val expression = intArrayOf(
                // Lips (outer + inner)
                61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405,
                314, 17, 84, 181, 91, 146,
                78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402,
                317, 14, 87, 178, 88, 95,
                // Eyelids
                33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
                // Brows
                70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
                336, 296, 334, 293, 300, 276, 283, 282, 295, 285
            )
            for (index in expression) if (index < flags.size) flags[index] = true
        }
    }
}

/** Immutable copy of the on-screen swap mesh, consumed by the video recorder. */
data class MeshSnapshot(
    val sourceBitmap: Bitmap,
    /** Vertex positions normalised to the analysis frame (0..1). */
    val vertices: FloatArray,
    /** Texture coordinates normalised to the source photo (0..1). */
    val texCoords: FloatArray,
    /** Per-vertex alpha: feather × pose fade × presence blend. */
    val alphas: FloatArray,
    val indices: ShortArray,
    val colourScaleR: Float,
    val colourScaleG: Float,
    val colourScaleB: Float,
    val colourOffsetR: Float = 0f,
    val colourOffsetG: Float = 0f,
    val colourOffsetB: Float = 0f,
    val hairBitmap: Bitmap? = null,
    val hairCentreX: Float = 0f,
    val hairCentreY: Float = 0f,
    val hairWidth: Float = 0f,
    val hairHeight: Float = 0f,
    val hairRollDeg: Float = 0f,
    val hairAlpha: Float = 0f,
    /** Per-vertex directional-light shade multiplier (v1.4.7). */
    val shades: FloatArray = FloatArray(0),
    /** Camera-noise-matched grain amount 0..0.035 (v1.4.7). */
    val grain: Float = 0f
)
