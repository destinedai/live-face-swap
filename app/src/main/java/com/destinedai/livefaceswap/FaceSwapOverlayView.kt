package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Paint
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

    // Last computed mesh, normalised to the analysis frame, for the video
    // recorder. Guarded by snapshotLock; written in onDraw, read by the
    // recorder thread.
    private val snapshotLock = Any()
    private val snapshotVertices = FloatArray(FaceMesh.VERTEX_COUNT * 2)
    private val snapshotAlphas = FloatArray(FaceMesh.VERTEX_COUNT)
    private val snapshotIndices = ShortArray(FaceMesh.TRIANGLES.size)
    private var snapshotIndexCount = 0
    private var snapshotValid = false
    private var snapshotTimeMs = 0L

    // Reused draw buffers.
    private val vertices = FloatArray(FaceMesh.VERTEX_COUNT * 2)
    private val vertexColors = IntArray(FaceMesh.VERTEX_COUNT)

    // Triangles that survive per-frame culling (mouth hole + flipped faces),
    // rebuilt each frame into this pre-allocated buffer.
    private val activeIndices = ShortArray(FaceMesh.TRIANGLES.size) // drawVertices takes short indices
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
            sourceBitmap = bitmap
            sourceAverageColor = averageColor
            val count = min(FaceMesh.VERTEX_COUNT, landmarks.size / 2)
            for (i in 0 until count) {
                texCoords[i * 2] = landmarks[i * 2] * bitmap.width
                texCoords[i * 2 + 1] = landmarks[i * 2 + 1] * bitmap.height
            }
            fallbackPending = false
            fallbackRect = null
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
            sourceBitmap = bitmap
            sourceAverageColor = averageColor
            fallbackRect = fallbackFaceRect(bitmap.width, bitmap.height)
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

            if (!hasTarget || reacquired || jumped) {
                // (Re)acquisition: snap straight to the face at its new position,
                // no smoothing drag from wherever it used to be. The presence
                // ramp blends opacity in over the next few frames.
                System.arraycopy(landmarks, 0, smoothed, 0, count * 2)
                hasTarget = true
                updatePoseEstimate()
                poseAlpha = targetPoseAlpha
            } else {
                // Adaptive smoothing: measure how far the face moved, then choose
                // how much of the new position to take. Still face -> smooth away
                // jitter. Fast movement -> follow almost immediately.
                var movement = 0f
                var moveSamples = 0
                var j = 0
                while (j < count) {
                    movement += abs(landmarks[j * 2] - smoothed[j * 2]) +
                        abs(landmarks[j * 2 + 1] - smoothed[j * 2 + 1])
                    moveSamples++
                    j += 8
                }
                movement /= max(1, moveSamples)
                val dtMs = if (lastTargetMs > 0L) now - lastTargetMs else 33L
                val baseAlpha = (0.45f + movement * 24f).coerceIn(0.45f, 0.90f)
                val alpha = smoothingAlpha(baseAlpha, dtMs)
                val expressionAlpha = smoothingAlpha(EXPRESSION_ALPHA, dtMs)
                for (k in 0 until count) {
                    // Expression landmarks (lips, eyelids, brows) follow almost
                    // immediately so opening her mouth or blinking syncs with no
                    // perceptible delay; the head outline stays steadier.
                    val a = if (isExpressionLandmark[k]) max(alpha, expressionAlpha) else alpha
                    smoothed[k * 2] += (landmarks[k * 2] - smoothed[k * 2]) * a
                    smoothed[k * 2 + 1] += (landmarks[k * 2 + 1] - smoothed[k * 2 + 1]) * a
                }
                updatePoseEstimate()
            }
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
        targetPoseAlpha = when {
            yawAmount <= FADE_START_YAW -> 1f
            yawAmount >= FADE_END_YAW -> 0f
            else -> 1f - (yawAmount - FADE_START_YAW) / (FADE_END_YAW - FADE_START_YAW)
        }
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

    private fun updateColourFilter() {
        if (sourceAverageColor == Color.TRANSPARENT || cameraAvgR < 0f) {
            paint.colorFilter = null
            colourScaleR = 1f; colourScaleG = 1f; colourScaleB = 1f
            return
        }
        val srcR = max(1f, Color.red(sourceAverageColor).toFloat())
        val srcG = max(1f, Color.green(sourceAverageColor).toFloat())
        val srcB = max(1f, Color.blue(sourceAverageColor).toFloat())
        // Nudge each channel toward the camera lighting, clamped so skin
        // tones are matched gently rather than forced.
        val scaleR = (cameraAvgR / srcR).coerceIn(0.75f, 1.30f)
        val scaleG = (cameraAvgG / srcG).coerceIn(0.75f, 1.30f)
        val scaleB = (cameraAvgB / srcB).coerceIn(0.75f, 1.30f)
        colourScaleR = scaleR; colourScaleG = scaleG; colourScaleB = scaleB
        val matrix = ColorMatrix(
            floatArrayOf(
                scaleR, 0f, 0f, 0f, 0f,
                0f, scaleG, 0f, 0f, 0f,
                0f, 0f, scaleB, 0f, 0f,
                0f, 0f, 0f, 1f, 0f
            )
        )
        paint.colorFilter = ColorMatrixColorFilter(matrix)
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
            val expansion = OVAL_EXPANSION - yawAmount * 0.09f
            val featherStart = FEATHER_START - yawAmount * 0.14f

            for (i in 0 until FaceMesh.VERTEX_COUNT) {
                var x = smoothed[i * 2] * imageWidth * scale + offsetX
                var y = smoothed[i * 2 + 1] * imageHeight * scale + offsetY
                if (isOvalVertex[i]) {
                    x = centroidX + (x - centroidX) * expansion
                    y = centroidY + (y - centroidY) * expansion
                }
                vertices[i * 2] = x
                vertices[i * 2 + 1] = y

                val ex = (x - centroidX) / (ovalRx * expansion)
                val ey = (y - centroidY) / (ovalRy * expansion)
                val ratio = hypot(ex, ey)
                // Oval vertices are always fully transparent: elliptical
                // distance alone leaves jaw-side points inside the ellipse
                // and therefore semi-opaque, producing a hard jaw edge. The
                // gradient then runs across the first ring of triangles.
                val feather = when {
                    isOvalVertex[i] -> 0f
                    ratio <= featherStart -> 1f
                    ratio >= 1f -> 0f
                    else -> (1f - ratio) / (1f - featherStart)
                }
                val alpha = (feather * poseAlpha * presenceAlpha * 255f).toInt().coerceIn(0, 255)
                vertexColors[i] = Color.argb(alpha, 255, 255, 255)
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
            val mouthOpen = mouthOpenness(smoothed, imageWidth, imageHeight) > MOUTH_OPEN_RATIO
            activeIndexCount = 0
            for (t in sourceTriangleArea.indices) {
                if (isMouthInteriorTriangle[t]) continue
                if (mouthOpen && mouthBoundaryVertexCount[t] >= 2) continue
                if (!triangleShouldDraw(sourceTriangleArea[t], targetTriangleArea[t], globalFlip)) continue
                activeIndices[activeIndexCount++] = FaceMesh.TRIANGLES[t * 3].toShort()
                activeIndices[activeIndexCount++] = FaceMesh.TRIANGLES[t * 3 + 1].toShort()
                activeIndices[activeIndexCount++] = FaceMesh.TRIANGLES[t * 3 + 2].toShort()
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
                for (i in 0 until FaceMesh.VERTEX_COUNT) {
                    snapshotVertices[i * 2] = (vertices[i * 2] - offsetX) * invW
                    snapshotVertices[i * 2 + 1] = (vertices[i * 2 + 1] - offsetY) * invH
                    snapshotAlphas[i] = Color.alpha(vertexColors[i]) / 255f
                }
                System.arraycopy(activeIndices, 0, snapshotIndices, 0, activeIndexCount)
                snapshotIndexCount = activeIndexCount
                snapshotValid = true
                snapshotTimeMs = SystemClock.uptimeMillis()
            }

            canvas.drawVertices(
                Canvas.VertexMode.TRIANGLES,
                FaceMesh.VERTEX_COUNT,
                vertices, 0,
                texCoords, 0,
                vertexColors, 0,
                activeIndices, 0,
                activeIndexCount,
                paint
            )
        }
    }

    /**
     * A copy of the mesh currently on screen, for video recording.
     * Vertices are normalised to the analysis frame (0..1), alphas already
     * include feathering, pose fade and presence blend. Null when no swap
     * is visible (no source, swap off, or face fully faded out).
     */
    fun meshSnapshot(): MeshSnapshot? {
        synchronized(stateLock) {
            val bitmap = sourceBitmap ?: return null
            if (!swapEnabled) return null
            synchronized(snapshotLock) {
                if (!snapshotValid || snapshotIndexCount == 0) return null
                // A stale snapshot would draw a frozen mask into the recording
                // after tracking/drawing stopped; refuse anything old.
                if (SystemClock.uptimeMillis() - snapshotTimeMs > SNAPSHOT_MAX_AGE_MS) return null
                val tex = FloatArray(FaceMesh.VERTEX_COUNT * 2)
                val invW = 1f / bitmap.width
                val invH = 1f / bitmap.height
                for (i in tex.indices step 2) {
                    tex[i] = texCoords[i] * invW
                    tex[i + 1] = texCoords[i + 1] * invH
                }
                return MeshSnapshot(
                    sourceBitmap = bitmap,
                    vertices = snapshotVertices.copyOf(),
                    texCoords = tex,
                    alphas = snapshotAlphas.copyOf(),
                    indices = snapshotIndices.copyOf(snapshotIndexCount),
                    colourScaleR = colourScaleR,
                    colourScaleG = colourScaleG,
                    colourScaleB = colourScaleB
                )
            }
        }
    }

    companion object {
        private const val FALLBACK_TEMPLATE_FRAMES = 12
        private const val SNAPSHOT_MAX_AGE_MS = 200L
        private const val WATCHDOG_REDRAW_MS = 260L
        private const val MOUTH_OPEN_RATIO = 0.16f
        private const val OVAL_EXPANSION = 1.05f
        private const val FEATHER_START = 0.90f

        /** Expression landmarks take at least this much of each new frame. */
        private const val EXPRESSION_ALPHA = 0.90f

        /** Yaw proxy (0 frontal … 1 profile) where the graceful fade runs. */
        private const val FADE_START_YAW = 0.52f
        private const val FADE_END_YAW = 0.88f

        /** Inner-lip ring: triangles inside it are left unmeshed (see above). */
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
    val colourScaleB: Float
)
