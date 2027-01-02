package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RecordingLogicTest {

    @Test
    fun `state machine accepts a clean record cycle`() {
        val machine = RecordingStateMachine()
        assertTrue(machine.beginStart())
        assertFalse(machine.beginStart()) // double-tap cannot restart
        assertTrue(machine.markRecording())
        assertTrue(machine.isRecording)
        assertTrue(machine.beginStop())
        assertFalse(machine.beginStop())
        machine.markIdle()
        assertEquals(RecordingState.IDLE, machine.state)
        assertTrue(machine.beginStart()) // can record again
    }

    @Test
    fun `state machine recovers from error`() {
        val machine = RecordingStateMachine()
        assertTrue(machine.beginStart())
        machine.markError()
        assertFalse(machine.isBusy)
        assertTrue(machine.beginStart())
    }

    @Test
    fun `stop during start is honoured`() {
        val machine = RecordingStateMachine()
        assertTrue(machine.beginStart())
        assertTrue(machine.beginStop())
        machine.markIdle()
        assertEquals(RecordingState.IDLE, machine.state)
    }

    @Test
    fun `face blends in within a few frames on first sight`() {
        val tracker = FacePresenceTracker()
        assertTrue(tracker.onFaceSeen(0L)) // acquisition
        // Visible immediately on the first frame, not a slow fade from zero.
        assertTrue(tracker.alpha >= FacePresenceTracker.BLEND_IN_FLOOR)
        tracker.advance(80L)
        assertTrue(tracker.alpha > 0.8f)
        tracker.advance(200L)
        assertEquals(1f, tracker.alpha, 0.001f)
    }

    @Test
    fun `face fades out immediately when lost - no lingering mask`() {
        val tracker = FacePresenceTracker()
        tracker.onFaceSeen(0L)
        tracker.onFaceSeen(300L) // tracked continuously to full blend
        tracker.advance(300L)
        assertEquals(1f, tracker.alpha, 0.001f)
        // Phone dropped: face gone. After the short dropout grace the fade
        // must be well under way, and fully hidden shortly after.
        // Anti-flicker grace (v1.4.6): brief dropouts never dip alpha.
        tracker.onFaceLost(400L)
        tracker.onFaceLost(520L)
        assertEquals(1f, tracker.alpha, 0.001f)
        tracker.onFaceLost(1100L)
        assertTrue("alpha should be fading, was ${tracker.alpha}", tracker.alpha < 0.6f)
        tracker.onFaceLost(1400L)
        assertEquals(0f, tracker.alpha, 0.001f)
        assertTrue(tracker.isFullyHidden)
    }

    @Test
    fun `brief detector dropout does not flicker the swap`() {
        val tracker = FacePresenceTracker()
        tracker.onFaceSeen(0L)
        tracker.onFaceSeen(300L) // tracked continuously, fully blended in
        tracker.onFaceLost(330L) // one missed frame
        assertFalse(tracker.onFaceSeen(363L)) // not a reacquisition
        assertTrue(tracker.alpha > 0.9f)
    }

    @Test
    fun `reacquisition after loss is reported so landmarks snap`() {
        val tracker = FacePresenceTracker()
        tracker.onFaceSeen(0L)
        tracker.advance(300L)
        tracker.onFaceLost(500L)
        tracker.onFaceLost(1400L)
        assertTrue(tracker.isFullyHidden)
        assertTrue(tracker.onFaceSeen(900L)) // snap, no drag from old position
        assertTrue(tracker.alpha >= FacePresenceTracker.BLEND_IN_FLOOR)
        tracker.advance(1100L)
        assertEquals(1f, tracker.alpha, 0.001f)
    }

    @Test
    fun `stalled results fade the mask via watchdog`() {
        val tracker = FacePresenceTracker()
        tracker.onFaceSeen(0L)
        tracker.onFaceSeen(300L)
        tracker.advance(300L)
        assertEquals(1f, tracker.alpha, 0.001f)
        // No further results at all (inference/camera stall): after the
        // stall timeout the mask must fade instead of freezing.
        tracker.advance(800L)
        assertEquals(1f, tracker.alpha, 0.001f) // stall grace, no flicker
        tracker.advance(1400L)
        assertTrue("alpha should fade on stall, was ${tracker.alpha}", tracker.alpha < 1f)
        tracker.advance(1800L)
        assertEquals(0f, tracker.alpha, 0.001f)
        assertTrue(tracker.isFullyHidden)
    }

    @Test
    fun `camera flip allowed while recording but not starting or stopping`() {
        // v1.5.1: front/back switch during recording keeps recording
        // (recorder holds last frame, audio tap is camera-independent).
        assertTrue(canFlipCamera(RecordingState.RECORDING))
        assertTrue(canFlipCamera(RecordingState.IDLE))
        assertTrue(canFlipCamera(RecordingState.ERROR))
        // Encoder coming up / finalising: flip must wait.
        assertFalse(canFlipCamera(RecordingState.STARTING))
        assertFalse(canFlipCamera(RecordingState.STOPPING))
    }

    @Test
    fun `camera flip gate debounces rapid flips and one in flight`() {
        val gate = CameraFlipGate(minIntervalMs = 600L)
        assertTrue(gate.tryAcquire(1_000L))
        assertTrue(gate.isInFlight)
        // Second tap while the rebind is in flight is dropped, however late.
        assertFalse(gate.tryAcquire(5_000L))
        gate.release()
        assertFalse(gate.isInFlight)
        // Released but inside the debounce interval: still dropped.
        assertFalse(gate.tryAcquire(1_599L))
        // Interval elapsed since the accepted flip: allowed again.
        assertTrue(gate.tryAcquire(1_600L))
        gate.release()
        gate.release() // idempotent: safety timeout + settle both release
        assertFalse(gate.isInFlight)
        assertTrue(gate.tryAcquire(2_200L))
    }

    @Test
    fun `acceptance - mid-record flip three times one recording PTS drift under 40ms`() {
        // Pure-logic encoding of the phone acceptance: record 10s, flip
        // front/back 3x mid-recording (700ms rebind gap each), stop once
        // -> one MP4, monotonic PTS, A/V drift < 40ms. The muxer/encoder
        // and real camera gaps are phone-only; what is proven here is
        // that flips never touch the recording lifecycle and the
        // recorder's held-frame PTS rule (repeat frames stamped "now",
        // guardedPtsUs monotonic) keeps video time on the wall clock
        // the audio sample clock also follows.
        val machine = RecordingStateMachine()
        assertTrue(machine.beginStart())
        assertTrue(machine.markRecording())
        assertFalse(machine.beginStart()) // flips never restart recording

        val gate = CameraFlipGate()
        val flipStartMs = listOf(2_000L, 5_000L, 8_000L)
        val rebindGapMs = 700L
        var flipsDone = 0
        var gateReleaseAtMs = -1L

        var lastPtsUs = -1L
        var maxStepUs = 0L
        val frameIntervalUs = 33_333L // recorder FRAME_INTERVAL_NS
        val totalFrames = 300 // 10s at 30fps
        for (frame in 0..totalFrames) {
            val wallUs = frame * frameIntervalUs
            val wallMs = wallUs / 1_000L
            if (gateReleaseAtMs in 0..wallMs) {
                gate.release()
                gateReleaseAtMs = -1L
            }
            if (flipsDone < flipStartMs.size && wallMs >= flipStartMs[flipsDone]) {
                // Flip accepted mid-recording; a second tap during the
                // rebind gap is debounced away.
                assertTrue(canFlipCamera(machine.state))
                assertTrue(gate.tryAcquire(wallMs))
                assertFalse(gate.tryAcquire(wallMs + 100L))
                gateReleaseAtMs = wallMs + rebindGapMs
                flipsDone++
                assertEquals(RecordingState.RECORDING, machine.state)
            }
            // New-camera frame stamped at its frame time, held frame
            // during the gap stamped "now" (VideoRecorder repeatDue):
            // either way the candidate PTS is the wall clock, never a
            // reset to zero or the stale pre-flip frame time.
            val ptsUs = guardedPtsUs(wallUs, lastPtsUs)
            if (lastPtsUs >= 0L) {
                assertTrue("PTS must increase: $ptsUs <= $lastPtsUs", ptsUs > lastPtsUs)
                maxStepUs = maxOf(maxStepUs, ptsUs - lastPtsUs)
            }
            lastPtsUs = ptsUs
        }
        assertEquals(3, flipsDone)
        assertTrue("max PTS step ${maxStepUs}us", maxStepUs <= 100_000L)
        val driftUs = kotlin.math.abs(lastPtsUs - totalFrames * frameIntervalUs)
        assertTrue("drift ${driftUs}us must be < 40ms", driftUs < 40_000L)

        // One stop finalises the single recording; flip waits while
        // STOPPING, then is allowed again once idle.
        assertTrue(machine.beginStop())
        assertFalse(canFlipCamera(machine.state))
        machine.markIdle()
        assertTrue(canFlipCamera(machine.state))
    }

    @Test
    fun `recording timer formats minutes and seconds`() {
        assertEquals("0:00", formatRecordingTime(0L))
        assertEquals("0:07", formatRecordingTime(7_400L))
        assertEquals("1:05", formatRecordingTime(65_000L))
        assertEquals("12:59", formatRecordingTime(779_000L))
    }
}
