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
    fun `recording timer formats minutes and seconds`() {
        assertEquals("0:00", formatRecordingTime(0L))
        assertEquals("0:07", formatRecordingTime(7_400L))
        assertEquals("1:05", formatRecordingTime(65_000L))
        assertEquals("12:59", formatRecordingTime(779_000L))
    }
}
