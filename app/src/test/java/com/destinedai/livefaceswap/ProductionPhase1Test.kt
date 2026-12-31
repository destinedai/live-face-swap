package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Phase 1 commercial-blocker regression tests (production audit).
 * Automated/JVM only — device verification is a separate gate.
 */
class ProductionPhase1Test {

    // Audit C-2: second recording in a session inherited the first
    // recording's audio timestamps. Two consecutive sessions must both
    // start near zero and stay strictly monotonic.
    @Test
    fun audioPtsRestartsForConsecutiveRecordings() {
        val clock = AudioPtsClock()
        val compensationUs = 40_000L

        // Session 1: 10 seconds of audio chunks.
        clock.reset()
        var startNs = 1_000_000_000L
        var last = -1L
        for (i in 0..100) {
            val arrival = startNs + i * 100_000_000L // every 100 ms
            val pts = clock.nextPtsUs(arrival, startNs, compensationUs)
            assertTrue("monotonic in session 1", pts > last)
            last = pts
        }
        assertTrue("session 1 reaches ~10s", last > 9_000_000L)
        assertTrue(clock.eosPtsUs() > last)

        // Session 2 starts later in wall-clock/monotonic time; its first
        // audio PTS must be near zero again, not offset by session 1.
        clock.reset()
        startNs += 60_000_000_000L
        val firstPts = clock.nextPtsUs(
            startNs + 50_000_000L, startNs, compensationUs
        )
        assertEquals(10_000L, firstPts)
        var last2 = firstPts
        for (i in 1..50) {
            val arrival = startNs + i * 100_000_000L
            val pts = clock.nextPtsUs(arrival, startNs, compensationUs)
            assertTrue("monotonic in session 2", pts > last2)
            last2 = pts
        }
    }

    @Test
    fun audioPtsClampsEarlyChunksAndStaysMonotonic() {
        val clock = AudioPtsClock()
        clock.reset()
        val startNs = 5_000_000_000L
        // Chunk timestamped before the compensation window clamps to 0.
        assertEquals(0L, clock.nextPtsUs(startNs, startNs, 40_000L))
        // Duplicate/out-of-order arrivals still move forward.
        assertEquals(1_000L, clock.nextPtsUs(startNs, startNs, 40_000L))
        assertEquals(2_000L, clock.eosPtsUs())
    }

    // Audit H-1: sample-size math must bound decoded size for huge inputs.
    @Test
    fun sampleSizeBoundsHugePhotos() {
        assertEquals(1, MainActivity.computeSampleSize(800, 600, 1024))
        assertEquals(2, MainActivity.computeSampleSize(4000, 3000, 1024))
        assertEquals(4, MainActivity.computeSampleSize(8000, 6000, 1024))
        // 200 MP-class input: decoded long edge stays in a safe range.
        val sample = MainActivity.computeSampleSize(20000, 10000, 1024)
        assertTrue(20000 / sample <= 2048)
        assertTrue(20000 / sample >= 1024)
    }
}
