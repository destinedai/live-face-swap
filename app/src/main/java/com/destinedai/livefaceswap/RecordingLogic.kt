package com.destinedai.livefaceswap

/**
 * Pure-Kotlin logic for video recording and face presence, kept free of
 * Android dependencies so it can be unit-tested on the JVM.
 */

/** Lifecycle of a video recording. */
enum class RecordingState {
    IDLE, STARTING, RECORDING, STOPPING, ERROR
}

/**
 * Guards recording transitions so double-taps, backgrounding mid-start, or an
 * encoder failure can never leave the UI believing it is recording when it is
 * not (or vice versa).
 */
class RecordingStateMachine {
    var state: RecordingState = RecordingState.IDLE
        private set

    val isBusy: Boolean
        get() = state == RecordingState.STARTING ||
            state == RecordingState.RECORDING ||
            state == RecordingState.STOPPING

    val isRecording: Boolean get() = state == RecordingState.RECORDING

    /** IDLE/ERROR → STARTING. Returns false if a recording is already busy. */
    fun beginStart(): Boolean {
        if (state != RecordingState.IDLE && state != RecordingState.ERROR) return false
        state = RecordingState.STARTING
        return true
    }

    /** STARTING → RECORDING once the encoder is actually running. */
    fun markRecording(): Boolean {
        if (state != RecordingState.STARTING) return false
        state = RecordingState.RECORDING
        return true
    }

    /** RECORDING/STARTING → STOPPING. */
    fun beginStop(): Boolean {
        if (state != RecordingState.RECORDING && state != RecordingState.STARTING) return false
        state = RecordingState.STOPPING
        return true
    }

    /** STOPPING → IDLE once the file is finalised (saved or discarded). */
    fun markIdle() {
        state = RecordingState.IDLE
    }

    fun markError() {
        state = RecordingState.ERROR
    }

    fun reset() {
        state = RecordingState.IDLE
    }
}

/**
 * Whether the front/back camera may be flipped in [state] (v1.5.1).
 *
 * RECORDING is allowed: the recorder runs on its own thread, holds the
 * last offered frame during the rebind gap, and the audio tap is
 * independent of the camera, so the recording stays continuous (the
 * swapped-face source is untouched; tracking resets and re-acquires on
 * the new camera). STARTING/STOPPING are not: the encoder is coming up
 * or finalising the file, and a rebind then could strand the recording
 * with no frames at exactly the moment it is being opened/closed.
 */
fun canFlipCamera(state: RecordingState): Boolean = when (state) {
    RecordingState.IDLE,
    RecordingState.RECORDING,
    RecordingState.ERROR -> true
    RecordingState.STARTING,
    RecordingState.STOPPING -> false
}

/**
 * Debounces camera flips: at most one rebind in flight, and accepted
 * flips are at least [minIntervalMs] apart, so rapid taps cannot thrash
 * the camera HAL with bind/unbind cycles mid-recording. Time is supplied
 * by the caller (monotonic milliseconds) for testability. [release] is
 * idempotent and must be called when the rebind settles (success,
 * failure/revert, or a safety timeout) so a hung bind cannot disable
 * flipping for the rest of the session.
 */
class CameraFlipGate(private val minIntervalMs: Long = DEFAULT_MIN_INTERVAL_MS) {
    private var lastAcceptedMs: Long? = null

    var isInFlight: Boolean = false
        private set

    /** True (and gate held) if a flip may start at [nowMs]. */
    fun tryAcquire(nowMs: Long): Boolean {
        if (isInFlight) return false
        val last = lastAcceptedMs
        if (last != null && nowMs - last < minIntervalMs) return false
        isInFlight = true
        lastAcceptedMs = nowMs
        return true
    }

    fun release() {
        isInFlight = false
    }

    companion object {
        const val DEFAULT_MIN_INTERVAL_MS = 600L
    }
}

/**
 * Tracks whether the camera face is present and how opaque the swapped face
 * should be, so the swap:
 *
 *  - blends IN within a few frames when a face appears (first upload, or the
 *    face coming back after she dropped/tilted the phone down),
 *  - fades OUT immediately when the face leaves the frame, so no frozen
 *    mask is ever left hanging over her body, shoes or the background — the
 *    overlay touches only the face, the rest of the scene is untouched,
 *  - snaps (no smoothing drag) when the face reappears somewhere new.
 *
 * Time is supplied by the caller (milliseconds, monotonic) for testability.
 */
class FacePresenceTracker(
    /** How long the blend-in ramp takes once a face is seen. ~4 frames. */
    private val blendInMs: Long = 1L,
    /** How long the fade-out takes once the face is lost. Fast: no lingering mask. */
    private val fadeOutMs: Long = 160L,
    /** Brief dropouts shorter than this keep tracking (blink of the detector). */
    private val dropoutGraceMs: Long = 650L,
    /** If results stop entirely for this long, fade even without a null result. */
    private val stallTimeoutMs: Long = 950L
) {
    /** Current swap opacity from presence alone (0 = hidden, 1 = fully in). */
    var alpha: Float = 0f
        private set

    /** True while a face is currently being tracked. */
    var facePresent: Boolean = false
        private set

    private var lastSeenMs: Long = -1L
    private var lastUpdateMs: Long = -1L

    /**
     * A face was seen at [nowMs]. Returns true when this is a (re)acquisition
     * after being lost — the caller must snap landmarks to the new position
     * instead of smoothing from wherever the face used to be.
     */
    fun onFaceSeen(nowMs: Long): Boolean {
        val reacquired = !facePresent
        facePresent = true
        lastSeenMs = nowMs
        // Visible on the very first frame back, then ramp to full.
        if (alpha < BLEND_IN_FLOOR) alpha = BLEND_IN_FLOOR
        advance(nowMs)
        return reacquired
    }

    /** No face in the latest frame at [nowMs]. */
    fun onFaceLost(nowMs: Long) {
        if (facePresent && lastSeenMs >= 0 && nowMs - lastSeenMs > dropoutGraceMs) {
            facePresent = false
        }
        advance(nowMs)
    }

    /** Advances the alpha ramp to [nowMs] and returns the current alpha. */
    fun advance(nowMs: Long): Float {
        // Watchdog: inference/camera stalls may stop null results too. A
        // face not seen for stallTimeoutMs is lost, so onDraw can fade the
        // mask instead of leaving it frozen indefinitely.
        if (facePresent && lastSeenMs >= 0 && nowMs - lastSeenMs > stallTimeoutMs) {
            facePresent = false
        }
        if (lastUpdateMs < 0) {
            lastUpdateMs = nowMs
            return alpha
        }
        val dt = (nowMs - lastUpdateMs).coerceAtLeast(0L)
        lastUpdateMs = nowMs
        alpha = if (facePresent) {
            // Start the ramp part-way up so the face is visibly back on the
            // very first frame, then complete the blend over ~5 frames.
            val start = if (alpha < BLEND_IN_FLOOR) BLEND_IN_FLOOR else alpha
            (start + dt.toFloat() / blendInMs.toFloat()).coerceAtMost(1f)
        } else {
            (alpha - dt.toFloat() / fadeOutMs.toFloat()).coerceAtLeast(0f)
        }
        return alpha
    }

    /** True when fully faded out and safe to forget the old position. */
    val isFullyHidden: Boolean get() = !facePresent && alpha <= 0f

    fun reset() {
        alpha = 0f
        facePresent = false
        lastSeenMs = -1L
        lastUpdateMs = -1L
    }

    companion object {
        /** Alpha on the first reacquired frame — visible immediately, not a pop. */
        const val BLEND_IN_FLOOR = 1f

        /**
         * Centroid jump (normalised frame units) above which a still-tracked
         * face is treated as having teleported (phone whipped back up) and
         * landmarks snap instead of dragging across the screen.
         */
        const val SNAP_JUMP_DISTANCE = 0.16f
    }
}

/** Formats a recording duration as m:ss for the timer pill. */
fun formatRecordingTime(elapsedMs: Long): String {
    val totalSeconds = (elapsedMs.coerceAtLeast(0L) / 1000L).toInt()
    val minutes = totalSeconds / 60
    val seconds = totalSeconds % 60
    return "%d:%02d".format(minutes, seconds)
}
