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
 *  - Finishing chain, in order: dBFS noise gate (-42 dBFS open / -48 dBFS
 *    close, hysteresis + hold) -> brightness EQ -> tremor -> de-esser
 *    (5.5-7.5 kHz band, at most -6 dB) -> 3:1 compressor (-18 dBFS
 *    threshold) -> brickwall limiter at -1 dBFS. The de-esser/compressor
 *    are faded out on the Natural bypass so Natural stays a clean,
 *    level-true delay; the gate and limiter always run.
 *
 * Honest latency: the vocoder emits input sample 0 after fftSize-hopSize
 * samples (1536 = 32.0 ms at 48 kHz for 2048/512), plus one input chunk
 * and one output chunk of buffering in the engine (256 frames each =
 * 5.3 ms) — see [dspLatencyMs] / [latencyBudgetMs]. All buffers are
 * pre-allocated; [process] allocates nothing.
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

    // Finishing-chain dynamics (see class doc for order/parameters).
    private val gate = DbNoiseGate(sampleRate)
    private val deEsser = DeEsser(sampleRate)
    private val compressorLimiter = VoiceCompressorLimiter(sampleRate)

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

    /**
     * Applies a preset (or slider values) as new smoothed targets.
     * Pitch is clamped to ±12 semitones and the independent formant ratio
     * to 0.80-1.25 (the range that stays natural; wider formant shifts
     * were the chipmunk/robot artefact). Non-finite values fall back to
     * neutral instead of poisoning the smoothed state.
     */
    fun setSettings(pitchSemitones: Double, formantRatio: Double, brightness: Double, tremorDepth: Double) {
        val pitch = if (pitchSemitones.isFinite()) pitchSemitones else 0.0
        targetPitchRatio = 2.0.pow(
            pitch.coerceIn(MIN_PITCH_SEMITONES, MAX_PITCH_SEMITONES) / 12.0
        )
        targetFormantRatio = (if (formantRatio.isFinite()) formantRatio else 1.0)
            .coerceIn(MIN_FORMANT_RATIO, MAX_FORMANT_RATIO)
        targetBrightness = (if (brightness.isFinite()) brightness else 0.0)
            .coerceIn(-1.0, 1.0)
        targetTremorDepth = (if (tremorDepth.isFinite()) tremorDepth else 0.0)
            .coerceIn(0.0, 0.15)
    }

    /** Vocoder/bypass delay in samples: fftSize - hopSize (1536 @ 2048/512). */
    fun dspLatencySamples(): Int = fftSize - hopSize

    /** DSP latency in ms (32.0 ms at 48 kHz); excludes engine chunking. */
    fun dspLatencyMs(): Double = dspLatencySamples() * 1000.0 / sampleRate

    /**
     * End-to-end budget: DSP latency plus one input chunk and one output
     * chunk of engine buffering (256 frames = 5.3 ms each at 48 kHz, so
     * 42.7 ms total). The device HAL buffer (AudioRecord/AudioTrack
     * minimum) can add more on real hardware; this is the part we control.
     */
    fun latencyBudgetMs(chunkFrames: Int = 256): Double =
        dspLatencyMs() + 2.0 * max(chunkFrames, 0) * 1000.0 / sampleRate

    /**
     * Recommended A/V sync offset for the recorder: shift the audio
     * timestamp earlier by the DSP latency, capped to the supported
     * 0..-10 ms adjustment range (full -32 ms would delay video visibly;
     * -10 ms is the largest correction the sync control allows).
     */
    fun recommendedSyncOffsetMs(): Double = clampSyncOffsetMs(-dspLatencyMs())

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
        lowPassState = 0.0; tremorPhase = 0.0
        gate.reset(); deEsser.reset(); compressorLimiter.reset()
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
            val clean = if (v.isFinite()) v.coerceIn(-1.5, 1.5) else 0.0
            // Gate detector runs on the (undelayed) input: the 32 ms DSP
            // delay acts as lookahead, so the gate is fully open before
            // the delayed onset arrives and hold covers the delayed tail.
            gate.observe(clean)
            inFifo[inWrite] = clean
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
            // De-esser/compressor fade with the vocoder path so the
            // Natural bypass remains a clean, level-true delay.
            output[i] = finishSample(mixed, dynamicsAmount = 1.0 - bypassMix).toFloat()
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

    /**
     * Finishing chain: gate -> brightness EQ -> tremor -> de-esser ->
     * compressor -> -1 dBFS limiter. [dynamicsAmount] fades the
     * de-esser/compressor out on the Natural bypass (gate and limiter
     * always run: silence/feedback protection and the ceiling are not
     * optional).
     */
    private fun finishSample(sample: Double, dynamicsAmount: Double): Double {
        var x = (if (sample.isFinite()) sample else 0.0) * gate.nextGain()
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
        x = deEsser.process(x, dynamicsAmount)
        return compressorLimiter.process(x, dynamicsAmount)
    }

    companion object {
        const val MIN_PITCH_SEMITONES = -12.0
        const val MAX_PITCH_SEMITONES = 12.0
        const val MIN_FORMANT_RATIO = 0.80
        const val MAX_FORMANT_RATIO = 1.25
        const val MIN_SYNC_OFFSET_MS = -10.0
        const val MAX_SYNC_OFFSET_MS = 0.0
        private const val TREMOR_HZ = 5.0

        /** Clamps a requested A/V sync offset to the supported 0..-10 ms. */
        fun clampSyncOffsetMs(requestedMs: Double): Double =
            if (requestedMs.isFinite()) {
                requestedMs.coerceIn(MIN_SYNC_OFFSET_MS, MAX_SYNC_OFFSET_MS)
            } else {
                0.0
            }
    }
}


private fun linearToDb(linear: Double): Double =
    20.0 * kotlin.math.log10(max(linear, 1e-12))

private fun dbToLinear(db: Double): Double = 10.0.pow(db / 20.0)

/** One-pole coefficient reaching ~95% of target in [timeMs]. */
private fun smoothingCoeff(timeMs: Double, sampleRate: Int): Double =
    1.0 - exp(-3.0 / (timeMs / 1000.0 * sampleRate))

/** One-pole coefficient with time constant [timeMs] (~63% in that time). */
private fun envelopeCoeff(timeMs: Double, sampleRate: Int): Double =
    1.0 - exp(-1.0 / (timeMs / 1000.0 * sampleRate))

/**
 * dBFS noise gate with hysteresis, hold and smoothed gain.
 *
 * Opens above -42 dBFS (peak envelope), stays open through the
 * -48..-42 dBFS band, and only starts closing after the level has been
 * below -48 dBFS for the 100 ms hold — so word tails and inter-word
 * pauses are not chopped and the gate cannot chatter at one threshold.
 * Gain attack 2 ms, release 180 ms, closed floor -30 dB (not digital
 * zero: a hard-zero floor makes room tone pump audibly on/off).
 *
 * [observe] feeds the detector; [nextGain] advances/returns the gain.
 * Splitting them lets the shifter detect on undelayed input (lookahead)
 * while applying gain to the delayed output. [process] is the combined
 * form used by tests.
 */
internal class DbNoiseGate(private val sampleRate: Int) {
    enum class State { CLOSED, OPEN, HOLD, RELEASING }

    var state: State = State.CLOSED
        private set
    var gain: Double = FLOOR
        private set
    var levelDb: Double = -120.0
        private set

    private var envelope = 0.0
    private var holdSamplesRemaining = 0
    private val holdSamples = (HOLD_MS / 1000.0 * sampleRate).toInt()
    private val envelopeDecay = exp(-1.0 / (ENVELOPE_DECAY_MS / 1000.0 * sampleRate))
    private val attackCoeff = smoothingCoeff(ATTACK_MS, sampleRate)
    private val releaseCoeff = smoothingCoeff(RELEASE_MS, sampleRate)

    val isOpen: Boolean get() = state == State.OPEN || state == State.HOLD

    fun observe(sample: Double) {
        val magnitude = if (sample.isFinite()) kotlin.math.abs(sample) else 0.0
        envelope = max(magnitude, envelope * envelopeDecay)
        levelDb = linearToDb(envelope)
        when (state) {
            State.CLOSED, State.RELEASING -> {
                if (levelDb > OPEN_DBFS) state = State.OPEN
            }
            State.OPEN -> {
                if (levelDb < CLOSE_DBFS) {
                    state = State.HOLD
                    holdSamplesRemaining = holdSamples
                }
            }
            State.HOLD -> {
                if (levelDb >= CLOSE_DBFS) {
                    state = State.OPEN
                } else if (--holdSamplesRemaining <= 0) {
                    state = State.RELEASING
                }
            }
        }
    }

    fun nextGain(): Double {
        val target = if (isOpen) 1.0 else FLOOR
        val coeff = if (target > gain) attackCoeff else releaseCoeff
        gain += (target - gain) * coeff
        if (state == State.RELEASING && gain <= FLOOR + 0.001) {
            gain = FLOOR
            state = State.CLOSED
        }
        return gain
    }

    fun process(sample: Double): Double {
        observe(sample)
        return sample * nextGain()
    }

    fun reset() {
        state = State.CLOSED
        gain = FLOOR
        levelDb = -120.0
        envelope = 0.0
        holdSamplesRemaining = 0
    }

    companion object {
        const val OPEN_DBFS = -42.0
        const val CLOSE_DBFS = -48.0
        const val ATTACK_MS = 2.0
        const val HOLD_MS = 100.0
        const val RELEASE_MS = 180.0
        const val FLOOR = 0.03 // ≈ -30 dB closed-gate floor
        private const val ENVELOPE_DECAY_MS = 10.0
    }
}

/**
 * De-esser for the 5.5-7.5 kHz sibilance band.
 *
 * A constant-peak-gain RBJ band-pass (centre 6.5 kHz, Q 1.1) extracts
 * the sibilance band; its envelope drives a dynamic subtraction of that
 * same band signal, so reduction is ~0 dB at 500 Hz, 3-6 dB across
 * 5.5-7.5 kHz when sibilance is loud, and never more than -6 dB.
 * Reduction only engages above a -24 dBFS band level, so normal speech
 * brightness is untouched.
 */
internal class DeEsser(private val sampleRate: Int) {
    // RBJ band-pass coefficients (constant 0 dB peak gain), normalised.
    private val b0: Double
    private val b2: Double
    private val a1: Double
    private val a2: Double

    private var x1 = 0.0
    private var x2 = 0.0
    private var y1 = 0.0
    private var y2 = 0.0
    private var bandEnvelope = 0.0
    private var reduction = 0.0 // linear subtraction factor, 0..~0.499

    /** Current gain reduction in dB at band centre (<= 0, >= -6). */
    val reductionDb: Double
        get() = if (reduction <= 0.0) 0.0 else linearToDb(1.0 - reduction)

    private val envelopeAttack = envelopeCoeff(1.0, sampleRate)
    private val envelopeRelease = envelopeCoeff(60.0, sampleRate)
    private val reductionAttack = smoothingCoeff(2.0, sampleRate)
    private val reductionRelease = smoothingCoeff(80.0, sampleRate)

    init {
        val w = 2.0 * PI * CENTER_HZ / sampleRate
        val alpha = sin(w) / (2.0 * Q)
        val norm = 1.0 + alpha
        b0 = alpha / norm
        b2 = -alpha / norm
        a1 = -2.0 * cos(w) / norm
        a2 = (1.0 - alpha) / norm
    }

    fun process(sample: Double, amount: Double = 1.0): Double {
        val x = if (sample.isFinite()) sample else 0.0
        val band = b0 * x + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1; x1 = x
        y2 = y1; y1 = band
        val magnitude = kotlin.math.abs(band)
        val envCoeff = if (magnitude > bandEnvelope) envelopeAttack else envelopeRelease
        bandEnvelope += (magnitude - bandEnvelope) * envCoeff
        val excessDb = linearToDb(bandEnvelope) - THRESHOLD_DBFS
        val targetDb = (excessDb * SLOPE).coerceIn(0.0, MAX_REDUCTION_DB)
        val target = 1.0 - dbToLinear(-targetDb)
        val coeff = if (target > reduction) reductionAttack else reductionRelease
        reduction += (target - reduction) * coeff
        val applied = reduction * amount.coerceIn(0.0, 1.0)
        return x - applied * band
    }

    fun reset() {
        x1 = 0.0; x2 = 0.0; y1 = 0.0; y2 = 0.0
        bandEnvelope = 0.0
        reduction = 0.0
    }

    companion object {
        const val CENTER_HZ = 6_500.0
        const val Q = 1.1
        const val THRESHOLD_DBFS = -24.0
        const val MAX_REDUCTION_DB = 6.0
        private const val SLOPE = 0.3
    }
}

/**
 * 3:1 compressor (threshold -18 dBFS, attack 15 ms, release 120 ms
 * gain smoothing over a peak-hold detector, no makeup gain) followed by a brickwall limiter.
 *
 * The limiter is exactly linear below the -1 dBFS ceiling (0.891) and
 * clamps at the ceiling above it, so the output can never exceed
 * -1 dBFS; the compressor ahead of it means the clamp only ever catches
 * fast transients, not sustained signal. This replaces the old 0.82-knee
 * soft limiter whose asymptote was 0 dBFS.
 */
internal class VoiceCompressorLimiter(private val sampleRate: Int) {
    private var envelope = 0.0

    /** Current compressor gain reduction in dB (<= 0). */
    var gainReductionDb: Double = 0.0
        private set

    // Peak-hold detector (fast decay) + smoothed gain reduction: an
    // envelope smoothed with the 15 ms attack under-reads sine peaks by
    // >1 dB, so the static curve would never match the stated ratio.
    // Here attack/release are the gain-reduction smoothing times
    // (~95% of target in ATTACK_MS / RELEASE_MS).
    private val detectorDecay = exp(-1.0 / (DETECTOR_DECAY_MS / 1000.0 * sampleRate))
    private val attackCoeff = smoothingCoeff(ATTACK_MS, sampleRate)
    private val releaseCoeff = smoothingCoeff(RELEASE_MS, sampleRate)

    fun process(sample: Double, amount: Double = 1.0): Double {
        val x = if (sample.isFinite()) sample else 0.0
        envelope = max(kotlin.math.abs(x), envelope * detectorDecay)
        val envelopeDb = linearToDb(envelope)
        val targetGrDb = if (envelopeDb > THRESHOLD_DBFS) {
            -(envelopeDb - THRESHOLD_DBFS) * (1.0 - 1.0 / RATIO)
        } else {
            0.0
        }
        val coeff = if (targetGrDb < gainReductionDb) attackCoeff else releaseCoeff
        gainReductionDb += (targetGrDb - gainReductionDb) * coeff
        val compressed = x * dbToLinear(gainReductionDb * amount.coerceIn(0.0, 1.0))
        return compressed.coerceIn(-CEILING, CEILING)
    }

    fun reset() {
        envelope = 0.0
        gainReductionDb = 0.0
    }

    companion object {
        const val THRESHOLD_DBFS = -18.0
        const val RATIO = 3.0
        const val ATTACK_MS = 15.0
        const val RELEASE_MS = 120.0
        const val CEILING_DBFS = -1.0
        val CEILING: Double = dbToLinear(CEILING_DBFS) // 0.8912509…
        private const val DETECTOR_DECAY_MS = 30.0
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
            VoicePreset("Aged Woman", 2.0, 0.95, -0.5, tremorDepth = 0.05),
            // Warm/Bright: moderate pitch + matching independent formant.
            VoicePreset("Warm", -4.0, 0.88, -0.15),
            VoicePreset("Bright", 4.0, 1.12, 0.3),
            // Radio: near-natural pitch (+0.5 st lift) with strong presence
            // brightness; the de-esser/compressor keep it from going harsh.
            VoicePreset("Radio", 0.5, 1.02, 0.65)
        )
    }
}
