package com.destinedai.livefaceswap

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Real-time voice transformation DSP, in pure Kotlin with no Android
 * dependencies so it can be unit-tested on the JVM.
 *
 * Algorithm: phase-vocoder pitch shifting with spectral-envelope (formant)
 * preservation.
 *
 *  - A naive resample shifts pitch and formants together, which is exactly
 *    what makes voices sound like chipmunks or robots. Here the spectral
 *    envelope (the formant structure that gives a voice its character) is
 *    estimated, divided out, and re-applied shifted by its own smaller
 *    "formant" amount, while the harmonic excitation shifts by the full
 *    pitch amount. The result keeps a natural, human timbre at the moderate
 *    settings used by the presets.
 *  - Phase propagation uses measured true frequencies per bin, which keeps
 *    the output coherent instead of phasiness/robotic.
 *  - Parameters (pitch, formant, brightness) are smoothed toward their
 *    targets every frame, so switching presets or dragging sliders is
 *    click-free.
 *  - A gentle noise gate and soft limiter keep the output clean and prevent
 *    clipping or feedback squeal when monitoring through speakers.
 *
 * Latency is one FFT frame (2048 samples ≈ 43 ms at 48 kHz) plus hop
 * buffering. All buffers are pre-allocated; [process] allocates nothing.
 */
class VoicePitchShifter(
    private val sampleRate: Int = 48_000,
    private val fftSize: Int = 2048,
    private val hopSize: Int = 512
) {
    // Targets set from the UI; currents glide toward them for click-free changes.
    @Volatile var targetPitchRatio: Double = 1.0
    @Volatile var targetFormantRatio: Double = 1.0
    @Volatile var targetBrightness: Double = 0.0 // -1 dark … +1 bright
    @Volatile var targetTremorDepth: Double = 0.0

    private var pitchRatio = 1.0
    private var formantRatio = 1.0
    private var brightness = 0.0
    private var tremorDepth = 0.0
    private var tremorPhase = 0.0

    private val window = DoubleArray(fftSize) { i ->
        0.5 - 0.5 * cos(2.0 * PI * i / fftSize)
    }

    // Input / output overlap-add FIFOs (ring buffers).
    private val inFifo = DoubleArray(fftSize * 2)
    private var inWrite = 0
    private var inAvailable = 0
    private val outFifo = DoubleArray(fftSize * 2)
    private val outWindowSum = DoubleArray(fftSize * 2)
    private var outRead = 0
    private var outWrite = 0
    private var outAvailable = 0

    // FFT work buffers.
    private val fftRe = DoubleArray(fftSize)
    private val fftIm = DoubleArray(fftSize)
    private val magnitude = DoubleArray(fftSize / 2 + 1)
    private val phase = DoubleArray(fftSize / 2 + 1)
    private val prevPhase = DoubleArray(fftSize / 2 + 1)
    private val synthPhase = DoubleArray(fftSize / 2 + 1)
    private val envelope = DoubleArray(fftSize / 2 + 1)
    private val logMagnitude = DoubleArray(fftSize / 2 + 1)
    private val shiftedMagnitude = DoubleArray(fftSize / 2 + 1)
    private val shiftedFreq = DoubleArray(fftSize / 2 + 1)
    private val shiftedWeight = DoubleArray(fftSize / 2 + 1)
    private val frame = DoubleArray(fftSize)

    // Brightness EQ state (one-pole low-pass blend).
    private var lowPassState = 0.0
    private var gateGain = 0.0
    private var gateTarget = 0.0

    // Natural-preset bypass: a phase vocoder at ratio 1.0 still colours the
    // voice (bin remapping, phasiness), so near-neutral settings crossfade
    // to a clean delay line aligned with the vocoder latency instead.
    // Vocoder latency is fftSize-hopSize: input sample 0 is emitted in the
    // pull phase of the chunk that completes the first frame (samples
    // 1536..2047 for 2048/512), so a fftSize delay line would crossfade
    // signals 512 samples (10.7 ms) apart — audible echo/comb.
    private val bypassDelay = DoubleArray(fftSize - hopSize)
    private var bypassWrite = 0
    private var bypassMix = 0.0

    /** Applies a preset (or slider values) as new smoothed targets. */
    fun setSettings(pitchSemitones: Double, formantRatio: Double, brightness: Double, tremorDepth: Double) {
        targetPitchRatio = 2.0.pow(pitchSemitones / 12.0)
        targetFormantRatio = formantRatio.coerceIn(0.7, 1.4)
        targetBrightness = brightness.coerceIn(-1.0, 1.0)
        targetTremorDepth = tremorDepth.coerceIn(0.0, 0.15)
    }

    /**
     * Processes [count] mono samples from [input] into [output] (same count).
     * Output lags input by roughly one FFT frame; the first frames are the
     * priming silence of the overlap-add buffer.
     */
    /** Clears all state so a restart never replays the previous session. */
    fun reset() {
        inFifo.fill(0.0); outFifo.fill(0.0); outWindowSum.fill(0.0)
        prevPhase.fill(0.0); synthPhase.fill(0.0); bypassDelay.fill(0.0)
        inWrite = 0; inAvailable = 0; outRead = 0; outWrite = 0; outAvailable = 0
        bypassWrite = 0; bypassMix = 0.0
        lowPassState = 0.0; gateGain = 0.0; gateTarget = 0.0
        pitchRatio = targetPitchRatio; formantRatio = targetFormantRatio
        brightness = targetBrightness; tremorDepth = targetTremorDepth
    }

    private fun isNeutral(): Boolean =
        kotlin.math.abs(targetPitchRatio - 1.0) < 0.01 &&
            kotlin.math.abs(targetFormantRatio - 1.0) < 0.01 &&
            kotlin.math.abs(targetBrightness) < 0.01 &&
            targetTremorDepth < 0.001

    fun process(input: FloatArray, output: FloatArray, count: Int) {
        // Push input into the FIFO (sanitised: one NaN would poison the
        // overlap-add buffers forever).
        for (i in 0 until count) {
            val v = input[i].toDouble()
            inFifo[inWrite] = if (v.isFinite()) v.coerceIn(-1.5, 1.5) else 0.0
            inWrite = (inWrite + 1) % inFifo.size
            if (inAvailable < inFifo.size) inAvailable++
        }
        // Process every complete frame now available.
        while (inAvailable >= fftSize) {
            processFrame()
            // Consume one hop.
            inAvailable -= hopSize
        }
        // Pull output.
        for (i in 0 until count) {
            var sample = 0.0
            if (outAvailable > 0) {
                val w = outWindowSum[outRead]
                sample = if (w > 1e-6) outFifo[outRead] / w else 0.0
                outFifo[outRead] = 0.0
                outWindowSum[outRead] = 0.0
                outRead = (outRead + 1) % outFifo.size
                outAvailable--
            }
            // Bypass delay line, aligned to the vocoder's FFT-frame latency.
            val delayed = bypassDelay[bypassWrite]
            val raw = input[i].toDouble()
            bypassDelay[bypassWrite] = if (raw.isFinite()) raw else 0.0
            bypassWrite = (bypassWrite + 1) % bypassDelay.size
            val bypassTarget = if (isNeutral()) 1.0 else 0.0
            bypassMix += (bypassTarget - bypassMix) * 0.002
            val mixed = sample * (1.0 - bypassMix) + delayed * bypassMix
            output[i] = finishSample(mixed).toFloat()
        }
    }

    private fun processFrame() {
        // Glide parameters toward targets (click-free preset/slider changes).
        pitchRatio += (targetPitchRatio - pitchRatio) * 0.18
        formantRatio += (targetFormantRatio - formantRatio) * 0.18
        brightness += (targetBrightness - brightness) * 0.18
        tremorDepth += (targetTremorDepth - tremorDepth) * 0.1

        // Extract the oldest fftSize samples ending at the newest hop.
        val start = (inWrite - inAvailable + inFifo.size) % inFifo.size
        for (i in 0 until fftSize) {
            frame[i] = inFifo[(start + i) % inFifo.size]
        }

        // Noise gate level from this frame.
        var sumSquares = 0.0
        for (v in frame) sumSquares += v * v
        val rms = sqrt(sumSquares / fftSize)
        // Hysteresis so the gate does not chatter/pump at the threshold.
        gateTarget = when {
            rms > GATE_THRESHOLD -> 1.0
            rms < GATE_THRESHOLD * 0.55 -> GATE_FLOOR
            else -> gateTarget
        }

        // Window + FFT.
        for (i in 0 until fftSize) {
            fftRe[i] = frame[i] * window[i]
            fftIm[i] = 0.0
        }
        Fft.transform(fftRe, fftIm, inverse = false)

        val bins = fftSize / 2 + 1
        for (k in 0 until bins) {
            magnitude[k] = sqrt(fftRe[k] * fftRe[k] + fftIm[k] * fftIm[k])
            phase[k] = atan2(fftIm[k], fftRe[k])
            logMagnitude[k] = ln(magnitude[k] + 1e-9)
        }

        // Spectral envelope: smoothed log magnitude (formant structure).
        val smoothRadius = 24
        var windowSum = 0.0
        for (k in 0 until bins) {
            // Sliding-window average with clamped edges.
            if (k == 0) {
                windowSum = 0.0
                for (j in 0..smoothRadius) windowSum += logMagnitude[min(j, bins - 1)]
                for (j in 1..smoothRadius) windowSum += logMagnitude[0]
            } else {
                val add = logMagnitude[min(k + smoothRadius, bins - 1)]
                val remove = logMagnitude[max(k - smoothRadius - 1, 0)]
                windowSum += add - remove
            }
            envelope[k] = exp(windowSum / (2 * smoothRadius + 1))
        }

        // Shift bins by the pitch ratio, preserving formants separately.
        shiftedMagnitude.fill(0.0)
        shiftedFreq.fill(0.0)
        shiftedWeight.fill(0.0)
        val expectedAdvance = 2.0 * PI * hopSize / fftSize
        for (k in 1 until bins) {
            val delta = phase[k] - prevPhase[k] - expectedAdvance * k
            val wrapped = delta - 2.0 * PI * Math.round(delta / (2.0 * PI))
            val trueFreqBin = k + wrapped / expectedAdvance
            // Excitation (magnitude with envelope removed), re-shaped by the
            // envelope shifted by the (smaller) formant ratio, with linear
            // interpolation of the envelope instead of truncation.
            val excitation = magnitude[k] / max(envelope[k], 1e-9)
            val exactTarget = k * pitchRatio
            val envPos = (exactTarget / formantRatio).coerceIn(0.0, (bins - 1).toDouble())
            val envLo = envPos.toInt()
            val envHi = min(envLo + 1, bins - 1)
            val envFrac = envPos - envLo
            val envValue = envelope[envLo] * (1.0 - envFrac) + envelope[envHi] * envFrac
            val newMagnitude = excitation * envValue
            // Distribute energy over the two nearest target bins (power
            // domain) instead of keeping only the largest collision:
            // max-only mapping discards harmonics on down-shifts and leaves
            // the metallic/phasy holes heard on up-shifts.
            val targetLo = exactTarget.toInt()
            val frac = exactTarget - targetLo
            for (slot in 0..1) {
                val bin = targetLo + slot
                val weight = if (slot == 0) 1.0 - frac else frac
                if (bin < 1 || bin >= bins || weight <= 0.0) continue
                val power = newMagnitude * newMagnitude * weight
                shiftedMagnitude[bin] += power
                shiftedFreq[bin] += trueFreqBin * pitchRatio * power
                shiftedWeight[bin] += power
            }
        }
        System.arraycopy(phase, 0, prevPhase, 0, bins)
        // Convert accumulated power back to magnitude + weighted frequency,
        // then fill small spectral holes left by up-shifting by interpolating
        // neighbouring magnitudes (empty bins read as metallic ringing).
        for (k in 1 until bins) {
            if (shiftedWeight[k] > 0.0) {
                shiftedFreq[k] /= shiftedWeight[k]
                shiftedMagnitude[k] = sqrt(shiftedMagnitude[k])
            }
        }
        var k = 1
        while (k < bins) {
            if (shiftedMagnitude[k] > 0.0) { k++; continue }
            var end = k
            while (end < bins && shiftedMagnitude[end] <= 0.0) end++
            val left = if (k > 1) shiftedMagnitude[k - 1] else 0.0
            val right = if (end < bins) shiftedMagnitude[end] else 0.0
            if (left > 0.0 && right > 0.0 && end - k <= 3) {
                for (j in k until end) {
                    val t = (j - k + 1).toDouble() / (end - k + 1)
                    shiftedMagnitude[j] = left * (1.0 - t) + right * t
                    shiftedFreq[j] = j.toDouble()
                }
            }
            k = end
        }

        // Rebuild spectrum with propagated phases.
        fftRe.fill(0.0)
        fftIm.fill(0.0)
        for (k in 1 until bins) {
            if (shiftedMagnitude[k] <= 0.0) continue
            synthPhase[k] += shiftedFreq[k] * expectedAdvance
            fftRe[k] = shiftedMagnitude[k] * cos(synthPhase[k])
            fftIm[k] = shiftedMagnitude[k] * sin(synthPhase[k])
            if (k < fftSize / 2) {
                fftRe[fftSize - k] = fftRe[k]
                fftIm[fftSize - k] = -fftIm[k]
            }
        }
        Fft.transform(fftRe, fftIm, inverse = true)

        // Overlap-add one hop's worth of windowed output, tracking window sum
        // for exact amplitude normalisation.
        for (i in 0 until fftSize) {
            val index = (outWrite + i) % outFifo.size
            outFifo[index] += fftRe[i] * window[i]
            outWindowSum[index] += window[i] * window[i]
        }
        outWrite = (outWrite + hopSize) % outFifo.size
        outAvailable = min(outAvailable + hopSize, outFifo.size)
    }

    /** Brightness EQ, tremor (aged presets), gate and soft limiting. */
    private fun finishSample(sample: Double): Double {
        // Per-sample gate smoothing: fast attack, slow release. Updating
        // the gain once per FFT hop steps audibly (pumping/clicks).
        val gateCoeff = if (gateTarget > gateGain) 0.01 else 0.0008
        gateGain += (gateTarget - gateGain) * gateCoeff
        var x = sample * gateGain
        // One-pole low-pass; brightness blends between dark and present.
        val coefficient = 0.18 + 0.5 * ((brightness + 1.0) / 2.0) // 0.18…0.68
        lowPassState += coefficient * (x - lowPassState)
        x = if (brightness < 0) {
            // Darken: mostly the low-passed signal.
            lowPassState * (1.0 + brightness * 0.4) + x * (-brightness * 0.15)
        } else {
            // Brighten: add a little high-frequency presence.
            x + (x - lowPassState) * brightness * 0.7
        }
        if (tremorDepth > 0.001) {
            tremorPhase += 2.0 * PI * TREMOR_HZ / sampleRate
            x *= 1.0 - tremorDepth + tremorDepth * sin(tremorPhase)
        }
        // Soft limiter with a linear region: below the knee the signal is
        // untouched (the old always-on tanh compressed and dulled every
        // sample, including the Natural preset); above it, tanh rounds off.
        val knee = 0.82
        val ax = kotlin.math.abs(x)
        if (ax <= knee) return x
        val over = (ax - knee) / (1.0 - knee)
        val limited = knee + (1.0 - knee) * tanh(over)
        return if (x < 0) -limited else limited
    }

    companion object {
        private const val GATE_THRESHOLD = 0.004
        private const val GATE_FLOOR = 0.05
        private const val TREMOR_HZ = 5.0
    }
}

/** Iterative radix-2 FFT (in-place), sized for power-of-two lengths. */
object Fft {
    fun transform(re: DoubleArray, im: DoubleArray, inverse: Boolean) {
        val n = re.size
        // Bit-reversal permutation.
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j or bit
            if (i < j) {
                var tmp = re[i]; re[i] = re[j]; re[j] = tmp
                tmp = im[i]; im[i] = im[j]; im[j] = tmp
            }
        }
        var length = 2
        while (length <= n) {
            val angle = (if (inverse) 2.0 else -2.0) * PI / length
            val wRe = cos(angle)
            val wIm = sin(angle)
            var i = 0
            while (i < n) {
                var curRe = 1.0
                var curIm = 0.0
                for (k in 0 until length / 2) {
                    val aRe = re[i + k]
                    val aIm = im[i + k]
                    val bRe = re[i + k + length / 2] * curRe - im[i + k + length / 2] * curIm
                    val bIm = re[i + k + length / 2] * curIm + im[i + k + length / 2] * curRe
                    re[i + k] = aRe + bRe
                    im[i + k] = aIm + bIm
                    re[i + k + length / 2] = aRe - bRe
                    im[i + k + length / 2] = aIm - bIm
                    val nextRe = curRe * wRe - curIm * wIm
                    curIm = curRe * wIm + curIm * wRe
                    curRe = nextRe
                }
                i += length
            }
            length = length shl 1
        }
        if (inverse) {
            for (i in 0 until n) {
                re[i] /= n
                im[i] /= n
            }
        }
    }
}

/**
 * Voice presets. Settings are deliberately moderate — natural, real-sounding
 * voices rather than robot/chipmunk extremes. Pitch is in semitones relative
 * to her own voice; formant ratio shifts vocal character independently.
 */
data class VoicePreset(
    val name: String,
    val pitchSemitones: Double,
    val formantRatio: Double,
    val brightness: Double,
    val tremorDepth: Double = 0.0
) {
    companion object {
        val ALL: List<VoicePreset> = listOf(
            VoicePreset("Natural", 0.0, 1.00, 0.0),
            VoicePreset("Man", -3.5, 0.92, -0.1),
            VoicePreset("Deep Man", -5.0, 0.86, -0.2),
            VoicePreset("Woman", 3.5, 1.08, 0.15),
            VoicePreset("Young Boy", 5.0, 1.13, 0.25),
            VoicePreset("Young Girl", 6.0, 1.18, 0.35),
            VoicePreset("Aged Man", -2.0, 0.90, -0.55, tremorDepth = 0.05),
            VoicePreset("Aged Woman", 2.0, 0.95, -0.5, tremorDepth = 0.05)
        )
    }
}
