package com.destinedai.livefaceswap

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.log10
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

    // --- v1.4.9 voice dynamics (gate / de-esser / compressor / limiter) ---

    private fun sine(freqHz: Double, amplitude: Double, seconds: Double): FloatArray {
        val count = (sampleRate * seconds).toInt()
        return FloatArray(count) {
            (amplitude * sin(2 * PI * freqHz * it / sampleRate)).toFloat()
        }
    }

    /** Peak over the last [tailSeconds] (steady state, past priming). */
    private fun tailPeak(signal: FloatArray, tailSeconds: Double = 0.2): Double {
        val start = signal.size - (sampleRate * tailSeconds).toInt()
        var peak = 0.0
        for (i in start until signal.size) peak = maxOf(peak, abs(signal[i].toDouble()))
        return peak
    }

    private fun db(ratio: Double) = 20.0 * log10(ratio)

    @Test
    fun pitchAndFormantClampsAreTight() {
        val shifter = VoicePitchShifter(sampleRate = sampleRate)
        shifter.setSettings(24.0, 2.0, brightness = 0.0, tremorDepth = 0.0)
        assertEquals(2.0, shifter.targetPitchRatio, 1e-9) // +12 st max
        assertEquals(1.25, shifter.targetFormantRatio, 1e-9)
        shifter.setSettings(-24.0, 0.5, brightness = 0.0, tremorDepth = 0.0)
        assertEquals(0.5, shifter.targetPitchRatio, 1e-9) // -12 st max
        assertEquals(0.80, shifter.targetFormantRatio, 1e-9)
        // In-range values pass through unchanged (independent formant).
        shifter.setSettings(-4.0, 0.88, brightness = 0.0, tremorDepth = 0.0)
        assertEquals(2.0.pow(-4.0 / 12.0), shifter.targetPitchRatio, 1e-9)
        assertEquals(0.88, shifter.targetFormantRatio, 1e-9)
        // NaN falls back to neutral instead of poisoning smoothed state.
        shifter.setSettings(Double.NaN, Double.NaN, Double.NaN, Double.NaN)
        assertEquals(1.0, shifter.targetPitchRatio, 1e-9)
        assertEquals(1.0, shifter.targetFormantRatio, 1e-9)
    }

    @Test
    fun latencyBudgetAndSyncOffsetAreHonest() {
        val shifter = VoicePitchShifter(sampleRate = sampleRate)
        // 2048 FFT / 512 hop: first output after 1536 samples = 32.0 ms.
        assertEquals(1536, shifter.dspLatencySamples())
        assertEquals(32.0, shifter.dspLatencyMs(), 1e-9)
        // + one 256-frame input chunk + one 256-frame output chunk.
        assertEquals(42.667, shifter.latencyBudgetMs(256), 0.001)
        assertEquals(37.333, shifter.latencyBudgetMs(128), 0.001)
        // Sync adjustment range is 0..-10 ms; recommendation caps there.
        assertEquals(-10.0, shifter.recommendedSyncOffsetMs(), 1e-9)
        assertEquals(0.0, VoicePitchShifter.clampSyncOffsetMs(5.0), 1e-9)
        assertEquals(-5.0, VoicePitchShifter.clampSyncOffsetMs(-5.0), 1e-9)
        assertEquals(-10.0, VoicePitchShifter.clampSyncOffsetMs(-32.0), 1e-9)
        assertEquals(0.0, VoicePitchShifter.clampSyncOffsetMs(Double.NaN), 1e-9)
    }

    @Test
    fun gateHysteresisHoldAndRelease() {
        // Spec constants: -42 open / -48 close, attack 1-3 ms,
        // hold 80-150 ms, release 120-250 ms.
        assertEquals(-42.0, DbNoiseGate.OPEN_DBFS, 1e-9)
        assertEquals(-48.0, DbNoiseGate.CLOSE_DBFS, 1e-9)
        assertTrue(DbNoiseGate.ATTACK_MS in 1.0..3.0)
        assertTrue(DbNoiseGate.HOLD_MS in 80.0..150.0)
        assertTrue(DbNoiseGate.RELEASE_MS in 120.0..250.0)

        val gate = DbNoiseGate(sampleRate)
        fun feed(amplitude: Double, seconds: Double) {
            repeat((sampleRate * seconds).toInt()) { gate.process(amplitude) }
        }
        // Below close (-50 dBFS): stays closed at the floor.
        feed(0.00316, 0.2)
        assertTrue("gate opened on -50 dBFS", !gate.isOpen)
        assertEquals(DbNoiseGate.FLOOR, gate.gain, 1e-6)
        // Inside the hysteresis band from below (-45 dBFS): still closed.
        feed(0.00562, 0.2)
        assertTrue("hysteresis: -45 dBFS opened a closed gate", !gate.isOpen)
        // Above open (-40 dBFS): opens, gain ~1 within the 2 ms attack.
        feed(0.01, 0.01)
        assertTrue("gate did not open on -40 dBFS", gate.isOpen)
        assertTrue("attack too slow: gain ${gate.gain}", gate.gain > 0.9)
        // Back into the band (-45 dBFS): stays open (no chatter).
        feed(0.00562, 0.3)
        assertTrue("hysteresis: -45 dBFS closed an open gate", gate.isOpen)
        assertTrue(gate.gain > 0.99)
        // Below close (-60 dBFS): hold keeps gain up first…
        feed(0.001, 0.05)
        assertTrue("hold did not keep gate open", gate.isOpen && gate.gain > 0.99)
        // …then release brings it down, and it ends fully closed.
        feed(0.001, 0.1)
        assertTrue("release too slow: gain ${gate.gain}", gate.gain < 0.7)
        feed(0.001, 0.5)
        assertTrue("gate never closed", !gate.isOpen)
        assertEquals(DbNoiseGate.FLOOR, gate.gain, 1e-6)
    }

    @Test
    fun gateAttenuatesQuietAndPassesLoudThroughShifter() {
        // -54 dBFS sine: below close threshold, floor-attenuated.
        val quiet = runShifter(sine(500.0, 0.002, 1.0), 0.0, 1.0)
        assertTrue("quiet signal leaked: ${tailPeak(quiet)}", tailPeak(quiet) < 0.0005)
        // -14 dBFS sine: gate open, Natural bypass passes it level-true.
        val loud = runShifter(sine(500.0, 0.2, 1.0), 0.0, 1.0)
        assertTrue("loud signal gated: ${tailPeak(loud)}", tailPeak(loud) > 0.15)
    }

    @Test
    fun deEsserCutsSibilanceBandOnly() {
        fun steadyGainDb(freqHz: Double, amplitude: Double): Double {
            val deEsser = DeEsser(sampleRate)
            val input = sine(freqHz, amplitude, 0.5)
            val output = FloatArray(input.size) {
                deEsser.process(input[it].toDouble()).toFloat()
            }
            return db(tailPeak(output) / amplitude)
        }
        // Loud sibilance band: 3-6 dB reduction across 5.5-7.5 kHz.
        for (freq in listOf(5_500.0, 6_500.0, 7_500.0)) {
            val gain = steadyGainDb(freq, 0.5)
            assertTrue("de-esser at $freq Hz: $gain dB", gain in -6.2..-2.8)
        }
        // Voice fundamental region unaffected.
        val low = steadyGainDb(500.0, 0.5)
        assertTrue("de-esser touched 500 Hz: $low dB", low > -0.5)
        // Quiet sibilance below the -24 dBFS band threshold untouched.
        val quiet = steadyGainDb(6_500.0, 0.03)
        assertTrue("de-esser touched quiet 6.5 kHz: $quiet dB", quiet > -0.5)
        // Reset clears reduction state.
        val deEsser = DeEsser(sampleRate)
        sine(6_500.0, 0.5, 0.2).forEach { deEsser.process(it.toDouble()) }
        assertTrue(deEsser.reductionDb < -3.0)
        deEsser.reset()
        assertEquals(0.0, deEsser.reductionDb, 1e-9)
    }

    @Test
    fun compressorRatioThresholdAndLimiterCeiling() {
        assertTrue(VoiceCompressorLimiter.RATIO in 2.5..4.0)
        assertEquals(-18.0, VoiceCompressorLimiter.THRESHOLD_DBFS, 1e-9)
        assertTrue(VoiceCompressorLimiter.ATTACK_MS in 10.0..20.0)
        assertTrue(VoiceCompressorLimiter.RELEASE_MS in 80.0..150.0)
        assertEquals(0.891, VoiceCompressorLimiter.CEILING, 0.001)

        fun steady(amplitude: Double): Pair<Double, Double> {
            val comp = VoiceCompressorLimiter(sampleRate)
            val input = sine(500.0, amplitude, 0.5)
            var peakGr = 0.0
            val output = FloatArray(input.size) {
                val y = comp.process(input[it].toDouble()).toFloat()
                // Peak GR over the steady-state tail (sampling GR at the
                // final sample lands on a sine zero-crossing).
                if (it >= input.size - sampleRate / 5) {
                    peakGr = minOf(peakGr, comp.gainReductionDb)
                }
                y
            }
            return tailPeak(output) to peakGr
        }
        // -12 dBFS peak: 6 dB over threshold -> -4 dB GR at 3:1.
        val (peak25, gr25) = steady(0.25)
        assertEquals(-4.0, gr25, 0.6)
        // -6 dBFS peak: 12 dB over -> -8 dB GR; output only +2 dB for
        // +6 dB in, which is exactly the 3:1 ratio.
        val (peak50, gr50) = steady(0.5)
        assertEquals(-8.0, gr50, 0.6)
        assertEquals(2.0, db(peak50 / peak25), 0.4)
        // Quiet (-26 dBFS, below threshold): untouched.
        val (peakQuiet, grQuiet) = steady(0.05)
        assertEquals(0.0, grQuiet, 1e-9)
        assertEquals(0.05, peakQuiet, 0.001)

        // Attack: most of the -8 dB GR for a -6 dBFS step within 20 ms.
        // Release: GR mostly gone 150 ms after the signal stops.
        val timed = VoiceCompressorLimiter(sampleRate)
        repeat((sampleRate * 0.02).toInt()) { timed.process(0.5) }
        assertTrue("attack too slow: GR ${timed.gainReductionDb}", timed.gainReductionDb < -6.0)
        repeat((sampleRate * 0.5).toInt()) { timed.process(0.5) }
        repeat((sampleRate * 0.15).toInt()) { timed.process(0.0) }
        assertTrue("release too slow: GR ${timed.gainReductionDb}", timed.gainReductionDb > -2.0)

        // Limiter: ceiling never exceeded even on a +9.5 dBFS sine…
        val comp = VoiceCompressorLimiter(sampleRate)
        var peak = 0.0
        sine(500.0, 3.0, 0.5).forEach {
            peak = maxOf(peak, abs(comp.process(it.toDouble())))
        }
        assertTrue("ceiling exceeded: $peak", peak <= VoiceCompressorLimiter.CEILING + 1e-9)
        assertTrue("limiter never engaged: $peak", peak > 0.88)
        // …and exactly linear below the ceiling (compressor faded out).
        val linear = VoiceCompressorLimiter(sampleRate)
        var linearPeak = 0.0
        sine(500.0, 0.8, 0.2).forEach {
            linearPeak = maxOf(linearPeak, abs(linear.process(it.toDouble(), amount = 0.0)))
        }
        assertEquals(0.8, linearPeak, 0.001)
    }

    @Test
    fun warmBrightRadioPresetsExistAndStayInRange() {
        val byName = VoicePreset.ALL.associateBy { it.name }
        // Existing eight preserved, in order, Natural first.
        assertEquals(
            listOf(
                "Natural", "Man", "Deep Man", "Woman", "Young Boy",
                "Young Girl", "Aged Man", "Aged Woman"
            ),
            VoicePreset.ALL.take(8).map { it.name }
        )
        assertEquals(11, VoicePreset.ALL.size)
        val warm = byName.getValue("Warm")
        assertEquals(-4.0, warm.pitchSemitones, 1e-9)
        assertEquals(0.88, warm.formantRatio, 1e-9)
        val bright = byName.getValue("Bright")
        assertEquals(4.0, bright.pitchSemitones, 1e-9)
        assertEquals(1.12, bright.formantRatio, 1e-9)
        val radio = byName.getValue("Radio")
        assertEquals(0.5, radio.pitchSemitones, 1e-9)
        assertTrue("Radio needs presence brightness", radio.brightness >= 0.5)
        for (preset in VoicePreset.ALL) {
            assertTrue(
                "${preset.name} formant out of range",
                preset.formantRatio in 0.80..1.25
            )
            assertTrue(
                "${preset.name} pitch out of range",
                preset.pitchSemitones in -12.0..12.0
            )
        }
    }

    @Test
    fun radioPresetThroughShifterNeverExceedsCeiling() {
        val radio = VoicePreset.ALL.first { it.name == "Radio" }
        val shifter = VoicePitchShifter(sampleRate = sampleRate)
        shifter.setSettings(
            radio.pitchSemitones, radio.formantRatio,
            radio.brightness, radio.tremorDepth
        )
        val input = voiceLike(120.0, 1.0)
        val output = FloatArray(input.size)
        var offset = 0
        val inChunk = FloatArray(256)
        val outChunk = FloatArray(256)
        while (offset < input.size) {
            val count = minOf(256, input.size - offset)
            System.arraycopy(input, offset, inChunk, 0, count)
            shifter.process(inChunk, outChunk, count)
            System.arraycopy(outChunk, 0, output, offset, count)
            offset += count
        }
        var peak = 0f
        for (sample in output) {
            assertTrue(sample.isFinite())
            peak = maxOf(peak, abs(sample))
        }
        assertTrue("Radio exceeded -1 dBFS ceiling: $peak", peak <= 0.8913f)
        assertTrue("Radio too quiet: $peak", peak > 0.05f)
    }

    @Test
    fun smallEngineChunksKeepNaturalAlignment() {
        // Engine chunk is 256 frames (128 also supported): Natural bypass
        // alignment (1536-sample delay) must not depend on chunk size.
        val input = voiceLike(120.0, 1.0)
        for (chunk in listOf(128, 256)) {
            val shifter = VoicePitchShifter(sampleRate = sampleRate)
            shifter.setSettings(0.0, 1.0, brightness = 0.0, tremorDepth = 0.0)
            val output = FloatArray(input.size)
            val inChunk = FloatArray(chunk)
            val outChunk = FloatArray(chunk)
            var offset = 0
            while (offset < input.size) {
                val count = minOf(chunk, input.size - offset)
                System.arraycopy(input, offset, inChunk, 0, count)
                shifter.process(inChunk, outChunk, count)
                System.arraycopy(outChunk, 0, output, offset, count)
                offset += count
            }
            var maxError = 0f
            for (i in sampleRate / 2 until output.size) {
                maxError = maxOf(maxError, abs(output[i] - input[i - 1536]))
            }
            assertTrue("chunk $chunk natural error $maxError", maxError < 0.02f)
        }
    }
}
