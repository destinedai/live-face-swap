package com.destinedai.livefaceswap

import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Offline verification of the voice DSP with synthetic, speech-like signals
 * (harmonic stacks with a formant-like spectral envelope). Checks that pitch
 * shifts by the intended amount, output never clips or produces NaNs, and
 * silence stays silent.
 */
class VoiceDspTest {

    private val sampleRate = 48_000

    /** Harmonic voice-like tone: fundamental + harmonics shaped by formants. */
    private fun voiceLike(fundamentalHz: Double, seconds: Double): FloatArray {
        val count = (sampleRate * seconds).toInt()
        val out = FloatArray(count)
        for (n in 0 until count) {
            var sample = 0.0
            for (harmonic in 1..24) {
                val freq = fundamentalHz * harmonic
                if (freq > 6000) break
                // Formant-ish envelope: peaks near 500 Hz and 1500 Hz.
                val envelope = 0.25 +
                    exp(-((freq - 500) * (freq - 500)) / (2 * 300.0 * 300.0)) +
                    0.6 * exp(-((freq - 1500) * (freq - 1500)) / (2 * 400.0 * 400.0))
                sample += envelope / harmonic * sin(2 * PI * freq * n / sampleRate)
            }
            out[n] = (sample * 0.22).toFloat()
        }
        return out
    }

    private fun exp(x: Double) = kotlin.math.exp(x)

    private fun runShifter(input: FloatArray, semitones: Double, formant: Double): FloatArray {
        val shifter = VoicePitchShifter(sampleRate = sampleRate)
        shifter.setSettings(semitones, formant, brightness = 0.0, tremorDepth = 0.0)
        // Prime parameter smoothing so the measurement is at steady state.
        val output = FloatArray(input.size)
        val chunk = 512
        var offset = 0
        val inChunk = FloatArray(chunk)
        val outChunk = FloatArray(chunk)
        while (offset < input.size) {
            val count = minOf(chunk, input.size - offset)
            System.arraycopy(input, offset, inChunk, 0, count)
            shifter.process(inChunk, outChunk, count)
            System.arraycopy(outChunk, 0, output, offset, count)
            offset += count
        }
        return output
    }

    /** Fundamental estimate by autocorrelation over the steady-state region. */
    private fun estimateFundamental(signal: FloatArray): Double {
        val start = signal.size / 2
        val length = minOf(signal.size - start, sampleRate / 2)
        val minPeriod = sampleRate / 400
        val maxPeriod = sampleRate / 60
        var bestPeriod = -1
        var bestScore = Double.NEGATIVE_INFINITY
        for (period in minPeriod..maxPeriod) {
            var score = 0.0
            var energy = 0.0
            for (i in 0 until length - period) {
                score += signal[start + i] * signal[start + i + period]
                energy += signal[start + i] * signal[start + i]
            }
            val normalised = score / (energy + 1e-12)
            if (normalised > bestScore) {
                bestScore = normalised
                bestPeriod = period
            }
        }
        return sampleRate.toDouble() / bestPeriod
    }

    private fun assertPitchShift(semitones: Double, formant: Double) {
        val input = voiceLike(120.0, 1.5)
        val output = runShifter(input, semitones, formant)
        val expected = 120.0 * 2.0.pow(semitones / 12.0)
        val measured = estimateFundamental(output)
        val errorSemitones = abs(12.0 * kotlin.math.log2(measured / expected))
        assertTrue(
            "shift $semitones st: expected ${expected}Hz, measured ${measured}Hz " +
                "(error $errorSemitones semitones)",
            errorSemitones < 1.0
        )
        // No clipping, no NaNs.
        var peak = 0f
        for (sample in output) {
            assertTrue("NaN in output", !sample.isNaN() && !sample.isInfinite())
            peak = maxOf(peak, abs(sample))
        }
        assertTrue("output clips: peak $peak", peak <= 1.0f)
        assertTrue("output too quiet: peak $peak", peak > 0.05f)
    }

    @Test
    fun womanPresetShiftsPitchUp() = assertPitchShift(3.5, 1.08)

    @Test
    fun manPresetShiftsPitchDown() = assertPitchShift(-3.5, 0.92)

    @Test
    fun youngGirlPresetShiftsPitchUpMore() = assertPitchShift(6.0, 1.18)

    @Test
    fun deepManPresetShiftsPitchDownMore() = assertPitchShift(-5.0, 0.86)

    @Test
    fun naturalPresetKeepsPitch() = assertPitchShift(0.0, 1.0)

    @Test
    fun silenceStaysSilent() {
        val output = runShifter(FloatArray(sampleRate), 4.0, 1.1)
        var peak = 0f
        for (sample in output) peak = maxOf(peak, abs(sample))
        assertTrue("silence produced output peak $peak", peak < 0.01f)
    }

    @Test
    fun presetSwitchingIsClickFree() {
        // Switch presets mid-stream; sample-to-sample jumps must stay bounded
        // (no clicks/pops from abrupt parameter changes).
        val input = voiceLike(140.0, 1.0)
        val shifter = VoicePitchShifter(sampleRate = sampleRate)
        val chunk = 512
        val inChunk = FloatArray(chunk)
        val outChunk = FloatArray(chunk)
        var maxJump = 0f
        var previous = 0f
        var offset = 0
        var presetIndex = 0
        while (offset < input.size) {
            if (offset % (chunk * 8) == 0) {
                val preset = VoicePreset.ALL[presetIndex % VoicePreset.ALL.size]
                shifter.setSettings(
                    preset.pitchSemitones, preset.formantRatio,
                    preset.brightness, preset.tremorDepth
                )
                presetIndex++
            }
            val count = minOf(chunk, input.size - offset)
            System.arraycopy(input, offset, inChunk, 0, count)
            shifter.process(inChunk, outChunk, count)
            for (i in 0 until count) {
                if (offset + i > sampleRate / 4) { // skip priming region
                    maxJump = maxOf(maxJump, abs(outChunk[i] - previous))
                }
                previous = outChunk[i]
            }
            offset += count
        }
        assertTrue("click detected: max sample jump $maxJump", maxJump < 0.35f)
    }

    @Test
    fun rmsIsSane() {
        val input = voiceLike(120.0, 1.0)
        val output = runShifter(input, 3.5, 1.08)
        var sum = 0.0
        for (i in output.size / 2 until output.size) sum += output[i] * output[i]
        val rms = sqrt(sum / (output.size / 2))
        assertTrue("RMS out of sane range: $rms", rms in 0.01..0.7)
    }

    @Test
    fun naturalPresetIsCleanBypassNotVocoder() {
        // Natural must be (delayed) identity, not phase-vocoder coloured.
        val input = voiceLike(120.0, 1.0)
        val output = runShifter(input, 0.0, 1.0)
        var maxError = 0f
        for (i in sampleRate / 2 until output.size) {
            // Bypass delay must equal vocoder latency fftSize-hopSize=1536,
            // not fftSize, or Natural crossfades 512 samples out of phase.
            maxError = maxOf(maxError, abs(output[i] - input[i - 1536]))
        }
        assertTrue("natural bypass error too large: $maxError", maxError < 0.02f)
    }

    @Test
    fun nanInputDoesNotPoisonOutput() {
        val shifter = VoicePitchShifter(sampleRate = sampleRate)
        shifter.setSettings(3.5, 1.08, brightness = 0.0, tremorDepth = 0.0)
        val bad = FloatArray(512) { Float.NaN }
        val out = FloatArray(512)
        repeat(8) { shifter.process(bad, out, 512) }
        val input = voiceLike(120.0, 0.5)
        var peak = 0f
        var offset = 0
        val inChunk = FloatArray(512)
        while (offset < input.size) {
            val count = minOf(512, input.size - offset)
            System.arraycopy(input, offset, inChunk, 0, count)
            shifter.process(inChunk, out, count)
            for (i in 0 until count) {
                assertTrue("NaN after poisoned input", out[i].isFinite())
                peak = maxOf(peak, abs(out[i]))
            }
            offset += count
        }
        assertTrue("no signal after NaN input: peak $peak", peak > 0.01f)
    }

    @Test
    fun resetClearsPreviousVoiceTail() {
        val shifter = VoicePitchShifter(sampleRate = sampleRate)
        shifter.setSettings(3.5, 1.08, brightness = 0.0, tremorDepth = 0.0)
        val input = voiceLike(120.0, 0.5)
        val out = FloatArray(512)
        var offset = 0
        val inChunk = FloatArray(512)
        while (offset < input.size) {
            val count = minOf(512, input.size - offset)
            System.arraycopy(input, offset, inChunk, 0, count)
            shifter.process(inChunk, out, count)
            offset += count
        }
        shifter.reset()
        val silence = FloatArray(512)
        var peak = 0f
        repeat(16) {
            shifter.process(silence, out, 512)
            for (sample in out) peak = maxOf(peak, abs(sample))
        }
        assertTrue("reset left audible tail: peak $peak", peak < 0.01f)
    }
}
