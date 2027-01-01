package com.destinedai.livefaceswap

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.AudioDeviceInfo
import android.media.MediaRecorder
import android.os.Build
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.util.Log
import androidx.core.content.ContextCompat
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/**
 * Live voice changer audio path:
 * microphone → [VoicePitchShifter] DSP → speaker/headphones, on its own
 * thread so it never competes with the camera/face-swap pipeline.
 *
 *  - 48 kHz mono float audio, small buffers, low-latency AudioTrack.
 *  - VOICE_COMMUNICATION capture (with echo cancellation / noise suppression
 *    when the device offers them) so monitoring through speakers is as
 *    feedback-resistant as possible; headphones are still recommended and
 *    the UI says so.
 *  - Can record the changed voice to a WAV clip while running.
 *  - Starts/stops cleanly: audio focus is requested and released, the audio
 *    mode is restored, and all native resources are freed on stop.
 */
class VoiceChangerEngine(private val context: Context) {

    private val pitchShifter = VoicePitchShifter(sampleRate = SAMPLE_RATE)

    @Volatile
    private var running = false
    private var audioThread: Thread? = null
    private var audioManager: AudioManager? = null
    private var focusRequest: AudioFocusRequest? = null
    private var previousAudioMode = AudioManager.MODE_NORMAL
    private var previousSpeakerphoneOn = false
    private var routedToSpeaker = false

    // Live native objects, kept so stop() can unblock the audio thread
    // (a blocking read/write otherwise outlives stop and a restart then
    // runs two loops at once: double voice, feedback, leaked mic).
    @Volatile private var activeRecord: AudioRecord? = null
    @Volatile private var activeTrack: AudioTrack? = null

    /** Serialises clip file writes (audio thread) against finish (UI). */
    private val clipLock = Any()

    // Clip recording state (written from the audio thread).
    @Volatile
    private var clipFile: File? = null
    private var clipStream: FileOutputStream? = null
    private var clipBytesWritten = 0L

    val isRunning: Boolean get() = running
    val isRecordingClip: Boolean get() = clipFile != null

    /**
     * Optional tap receiving every processed (changed-voice) chunk, used by
     * the video recorder as its audio track. Called on the audio thread with
     * the chunk and the total number of samples produced before it, so the
     * recorder can timestamp audio exactly. Must copy what it needs and
     * return quickly.
     */
    /**
     * Invoked on the audio thread when the loop dies on its own (dead mic,
     * focus loss) so the UI can turn itself off instead of showing "on"
     * over a dead changer. Not invoked for intentional stop().
     */
    @Volatile
    var onStoppedUnexpectedly: (() -> Unit)? = null

    @Volatile
    private var intentionalStop = false

    @Volatile
    var audioTap: ((samples: FloatArray, count: Int, samplesBefore: Long) -> Unit)? = null

    /**
     * When true the changed voice is not played through the speaker (used
     * while video recording, to prevent feedback into the microphone). The
     * tap and clip recording still receive the audio.
     */
    @Volatile
    var monitorMuted: Boolean = false

    /** Speaker-monitor gain cap for feedback safety; tap/clip stay full. */
    @Volatile private var monitorGain = 1f
    @Volatile private var usedVoiceCommunicationSource = false

    /** Total processed samples since start; the recorder's audio clock. */
    @Volatile
    var totalSamplesProduced: Long = 0L
        private set

    fun applyPreset(preset: VoicePreset) {
        pitchShifter.setSettings(
            preset.pitchSemitones, preset.formantRatio,
            preset.brightness, preset.tremorDepth
        )
    }

    fun applyCustom(
        pitchSemitones: Double,
        formantRatio: Double,
        brightness: Double = 0.0,
        tremorDepth: Double = 0.0
    ) {
        pitchShifter.setSettings(pitchSemitones, formantRatio, brightness, tremorDepth)
    }

    /**
     * Starts live voice changing. Caller must already hold RECORD_AUDIO
     * permission. Returns false if the audio path could not be opened.
     */
    @SuppressLint("MissingPermission") // checked by caller before enabling
    fun start(): Boolean {
        if (running) return true
        if (ContextCompat.checkSelfPermission(
                context, Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            Log.e(TAG, "RECORD_AUDIO permission not granted")
            return false
        }
        // Never start a second loop while a previous thread is still dying.
        if (audioThread?.isAlive == true) {
            Log.w(TAG, "Previous voice thread still stopping; refusing double start")
            return false
        }

        val minRecordBuffer = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT
        )
        val minTrackBuffer = AudioTrack.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT
        )
        if (minRecordBuffer <= 0 || minTrackBuffer <= 0) {
            Log.e(TAG, "Invalid audio buffer sizes: $minRecordBuffer / $minTrackBuffer")
            return false
        }

        val record = createAudioRecord(minRecordBuffer) ?: return false
        val track = try {
            AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(SAMPLE_RATE)
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build()
                )
                .setBufferSizeInBytes(maxOf(minTrackBuffer, CHUNK_FRAMES * 4 * 2))
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                .build()
        } catch (t: Throwable) {
            Log.e(TAG, "AudioTrack creation failed", t)
            record.release()
            return false
        }
        if (track.state != AudioTrack.STATE_INITIALIZED) {
            record.release()
            track.release()
            return false
        }

        // Echo cancellation / noise suppression when the device provides
        // them — and only count them when enabling actually took effect.
        var echoCanceler: AcousticEchoCanceler? = null
        try {
            if (AcousticEchoCanceler.isAvailable()) {
                val created = AcousticEchoCanceler.create(record.audioSessionId)
                if (created != null) {
                    created.enabled = true
                    if (created.enabled) echoCanceler = created else created.release()
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Echo canceller unavailable", t)
        }
        var noiseSuppressor: NoiseSuppressor? = null
        try {
            if (NoiseSuppressor.isAvailable()) {
                val created = NoiseSuppressor.create(record.audioSessionId)
                if (created != null) {
                    created.enabled = true
                    if (created.enabled) noiseSuppressor = created else created.release()
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Noise suppressor unavailable", t)
        }
        val feedbackProtected = usedVoiceCommunicationSource && echoCanceler != null
        if (!feedbackProtected) {
            Log.w(
                TAG,
                "Feedback protection limited (voiceComm=$usedVoiceCommunicationSource, " +
                    "aec=${echoCanceler != null}); speaker monitor gain capped"
            )
        }

        // Verify the native path actually starts before claiming success.
        try {
            record.startRecording()
            track.play()
        } catch (t: Throwable) {
            Log.e(TAG, "Audio start failed", t)
            try { echoCanceler?.release() } catch (_: Throwable) {}
            try { noiseSuppressor?.release() } catch (_: Throwable) {}
            record.release()
            track.release()
            return false
        }
        if (record.recordingState != AudioRecord.RECORDSTATE_RECORDING ||
            track.playState != AudioTrack.PLAYSTATE_PLAYING
        ) {
            Log.e(
                TAG,
                "Audio path did not start (record=${record.recordingState}, " +
                    "track=${track.playState})"
            )
            try { record.stop() } catch (_: Throwable) {}
            try { track.stop() } catch (_: Throwable) {}
            try { echoCanceler?.release() } catch (_: Throwable) {}
            try { noiseSuppressor?.release() } catch (_: Throwable) {}
            record.release()
            track.release()
            return false
        }

        requestAudioFocus(feedbackProtected)
        pitchShifter.reset()
        totalSamplesProduced = 0L
        activeRecord = record
        activeTrack = track
        intentionalStop = false
        running = true
        audioThread = thread(name = "voice-changer", priority = Thread.MAX_PRIORITY - 1) {
            runAudioLoop(record, track)
            try { echoCanceler?.release() } catch (_: Throwable) {}
            try { noiseSuppressor?.release() } catch (_: Throwable) {}
        }
        return true
    }

    @SuppressLint("MissingPermission")
    private fun createAudioRecord(minBuffer: Int): AudioRecord? {
        // VOICE_COMMUNICATION gives echo cancellation on most phones;
        // fall back to the plain microphone source if it cannot open.
        for (source in listOf(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            MediaRecorder.AudioSource.MIC
        )) {
            try {
                val record = AudioRecord.Builder()
                    .setAudioSource(source)
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setSampleRate(SAMPLE_RATE)
                            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(maxOf(minBuffer, CHUNK_FRAMES * 4 * 2))
                    .build()
                if (record.state == AudioRecord.STATE_INITIALIZED) {
                    usedVoiceCommunicationSource =
                        source == MediaRecorder.AudioSource.VOICE_COMMUNICATION
                    return record
                }
                record.release()
            } catch (t: Throwable) {
                Log.w(TAG, "AudioRecord source $source failed", t)
            }
        }
        return null
    }

    private fun runAudioLoop(record: AudioRecord, track: AudioTrack) {
        val input = FloatArray(CHUNK_FRAMES)
        val output = FloatArray(CHUNK_FRAMES)
        val monitorOutput = FloatArray(CHUNK_FRAMES)
        var monitorWasMuted = false
        try {
            while (running) {
                val read = record.read(input, 0, CHUNK_FRAMES, AudioRecord.READ_BLOCKING)
                if (read <= 0) {
                    // ERROR_DEAD_OBJECT and friends are fatal; continuing
                    // would busy-loop with running=true and a dead mic.
                    Log.e(TAG, "AudioRecord read failed: $read")
                    break
                }
                pitchShifter.process(input, output, read)
                writeClipSamples(output, read)
                audioTap?.invoke(output, read, totalSamplesProduced)
                totalSamplesProduced += read
                if (monitorMuted) {
                    if (!monitorWasMuted) {
                        // Drop queued monitor audio so unmuting does not
                        // burst stale voice through the speaker.
                        try { track.pause(); track.flush() } catch (_: Throwable) {}
                        monitorWasMuted = true
                    }
                    continue
                }
                if (monitorWasMuted) {
                    try { track.play() } catch (_: Throwable) {}
                    monitorWasMuted = false
                }
                val gain = monitorGain
                val monitorSamples = if (gain >= 0.999f) {
                    output
                } else {
                    for (i in 0 until read) monitorOutput[i] = output[i] * gain
                    monitorOutput
                }
                var written = 0
                var writeFailed = false
                while (written < read && running) {
                    val result = track.write(
                        monitorSamples, written, read - written, AudioTrack.WRITE_BLOCKING
                    )
                    if (result <= 0) {
                        Log.e(TAG, "AudioTrack write failed: $result")
                        writeFailed = true
                        break
                    }
                    written += result
                }
                if (writeFailed) break
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Voice audio loop failed", t)
        } finally {
            try { record.stop() } catch (_: Throwable) {}
            try { track.stop() } catch (_: Throwable) {}
            record.release()
            track.release()
            if (activeRecord === record) activeRecord = null
            if (activeTrack === track) activeTrack = null
            synchronized(clipLock) {
                finishClipFileLocked(clipFile)
                clipFile = null
            }
            val wasRunning = running
            running = false
            // Release focus/mode/speaker routing even on unexpected death:
            // leaking MODE_IN_COMMUNICATION mutes other apps' audio.
            abandonAudioFocus()
            if (wasRunning && !intentionalStop) {
                try { onStoppedUnexpectedly?.invoke() } catch (_: Throwable) {}
            }
        }
    }

    /** Stops live voice changing and releases audio focus/mode. */
    fun stop(unexpected: Boolean = false) {
        if (!running && audioThread?.isAlive != true) return
        intentionalStop = !unexpected
        running = false
        // Unblock the thread: a blocking AudioRecord.read / AudioTrack.write
        // does not notice the running flag on its own.
        try { activeRecord?.stop() } catch (_: Throwable) {}
        try {
            activeTrack?.pause()
            activeTrack?.flush()
            activeTrack?.stop()
        } catch (_: Throwable) {}
        try {
            audioThread?.join(1_500)
        } catch (_: InterruptedException) {
        }
        if (audioThread?.isAlive != true) audioThread = null
        abandonAudioFocus()
    }

    // --- Voice clip recording -------------------------------------------------

    /** Starts recording the changed voice to a WAV file in the cache dir. */
    fun startClipRecording(): Boolean {
        if (!running) return false
        synchronized(clipLock) {
            if (clipFile != null) return false
            return try {
                val file = File(context.cacheDir, "voice_clip_${System.currentTimeMillis()}.wav")
                val stream = FileOutputStream(file)
                // Placeholder header, patched with real sizes when finished.
                stream.write(ByteArray(WAV_HEADER_BYTES))
                clipStream = stream
                clipBytesWritten = 0
                clipFile = file
                true
            } catch (t: Throwable) {
                Log.e(TAG, "Clip recording start failed", t)
                false
            }
        }
    }

    /** Stops clip recording and returns the finished WAV file (or null). */
    fun stopClipRecording(): File? {
        synchronized(clipLock) {
            val file = clipFile ?: return null
            clipFile = null
            finishClipFileLocked(file)
            return if (file.exists() && file.length() > WAV_HEADER_BYTES) file else null
        }
    }

    private val clipBuffer: ByteBuffer =
        ByteBuffer.allocate(CHUNK_FRAMES * 2).order(ByteOrder.LITTLE_ENDIAN)

    private fun writeClipSamples(samples: FloatArray, count: Int) {
        synchronized(clipLock) {
        if (clipFile == null) return
        val stream = clipStream ?: return
        if (clipBytesWritten + count * 2L > MAX_CLIP_BYTES) {
            // Cap clip size (WAV header is 32-bit); keep clipFile so
            // stopClipRecording still returns the finished file.
            finishClipFileLocked(clipFile)
            return
        }
        try {
            clipBuffer.clear()
            for (i in 0 until count) {
                val pcm = (samples[i].coerceIn(-1f, 1f) * Short.MAX_VALUE).toInt()
                clipBuffer.putShort(pcm.toShort())
            }
            stream.write(clipBuffer.array(), 0, count * 2)
            clipBytesWritten += count * 2L
        } catch (t: Throwable) {
            Log.w(TAG, "Clip write failed", t)
        }
        }
    }

    /** Caller must hold clipLock. */
    private fun finishClipFileLocked(file: File?) {
        val stream = clipStream ?: return
        clipStream = null
        try {
            stream.flush()
            stream.close()
            if (file != null && clipBytesWritten > 0) {
                // Patch the WAV header with the real data size.
                val header = wavHeader(clipBytesWritten)
                java.io.RandomAccessFile(file, "rw").use { raf ->
                    raf.seek(0)
                    raf.write(header)
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Clip finish failed", t)
        }
    }

    private fun wavHeader(dataBytes: Long): ByteArray {
        val buffer = ByteBuffer.allocate(WAV_HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        buffer.put("RIFF".toByteArray(Charsets.US_ASCII))
        buffer.putInt((36 + dataBytes).toInt())
        buffer.put("WAVE".toByteArray(Charsets.US_ASCII))
        buffer.put("fmt ".toByteArray(Charsets.US_ASCII))
        buffer.putInt(16) // PCM fmt chunk size
        buffer.putShort(1) // PCM
        buffer.putShort(1) // mono
        buffer.putInt(SAMPLE_RATE)
        buffer.putInt(SAMPLE_RATE * 2) // byte rate (16-bit mono)
        buffer.putShort(2) // block align
        buffer.putShort(16) // bits per sample
        buffer.put("data".toByteArray(Charsets.US_ASCII))
        buffer.putInt(dataBytes.toInt())
        return buffer.array()
    }

    // --- Audio focus / mode ---------------------------------------------------

    private fun requestAudioFocus(feedbackProtected: Boolean) {
        try {
            val manager = context.getSystemService(AudioManager::class.java) ?: return
            audioManager = manager
            previousAudioMode = manager.mode
            previousSpeakerphoneOn = speakerphoneOn(manager)
            manager.mode = AudioManager.MODE_IN_COMMUNICATION
            routeMonitorToSpeaker(manager, feedbackProtected)
            val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                .setOnAudioFocusChangeListener { change ->
                    // A call/other app taking focus must not leave the mic
                    // open and the changer squealing underneath it.
                    if (change == AudioManager.AUDIOFOCUS_LOSS ||
                        change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT
                    ) {
                        Log.w(TAG, "Audio focus lost ($change); stopping voice changer")
                        stop(unexpected = true)
                    }
                }
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .build()
            focusRequest = request
            val focusResult = manager.requestAudioFocus(request)
            if (focusResult != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                Log.w(TAG, "Audio focus not granted: $focusResult")
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Audio focus request failed", t)
        }
    }

    /**
     * MODE_IN_COMMUNICATION + VOICE_COMMUNICATION usage routes playback to
     * the earpiece on many phones — the changed voice is then nearly
     * inaudible. Route the monitor to the loudspeaker unless headphones /
     * Bluetooth are connected (forcing speaker then would be wrong).
     */
    private fun routeMonitorToSpeaker(manager: AudioManager, feedbackProtected: Boolean) {
        routedToSpeaker = false
        monitorGain = 1f
        try {
            val hasHeadset: Boolean
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val devices = manager.availableCommunicationDevices
                hasHeadset = devices.any {
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                        it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                        it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                        it.type == AudioDeviceInfo.TYPE_USB_HEADSET
                }
                if (!hasHeadset) {
                    val speaker = devices.firstOrNull {
                        it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER
                    }
                    if (speaker != null) {
                        routedToSpeaker = manager.setCommunicationDevice(speaker)
                    }
                }
            } else {
                hasHeadset = wiredHeadsetOn(manager) || bluetoothScoOn(manager)
                if (!hasHeadset) {
                    setSpeakerphoneOn(manager, true)
                    routedToSpeaker = true
                }
            }
            // Speaker -> mic feedback: pitch-shifted monitor re-enters the
            // mic and shifts again (howl/chirp cascade). Cap monitor gain
            // on speaker route, harder when AEC/voice-comm is unavailable.
            // Headphones keep full gain; recording tap/clip are unaffected.
            monitorGain = when {
                hasHeadset -> 1f
                feedbackProtected -> 0.5f
                else -> 0.25f
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Speaker routing failed", t)
            monitorGain = 0.25f
        }
    }

    private fun abandonAudioFocus() {
        try {
            focusRequest?.let { audioManager?.abandonAudioFocusRequest(it) }
            val manager = audioManager
            if (manager != null && routedToSpeaker) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    manager.clearCommunicationDevice()
                } else {
                    setSpeakerphoneOn(manager, previousSpeakerphoneOn)
                }
            }
            routedToSpeaker = false
            audioManager?.mode = previousAudioMode
        } catch (t: Throwable) {
            Log.w(TAG, "Audio focus release failed", t)
        }
        focusRequest = null
    }

    @Suppress("DEPRECATION")
    private fun speakerphoneOn(manager: AudioManager): Boolean = manager.isSpeakerphoneOn

    @Suppress("DEPRECATION")
    private fun setSpeakerphoneOn(manager: AudioManager, on: Boolean) {
        manager.isSpeakerphoneOn = on
    }

    @Suppress("DEPRECATION")
    private fun wiredHeadsetOn(manager: AudioManager): Boolean = manager.isWiredHeadsetOn

    @Suppress("DEPRECATION")
    private fun bluetoothScoOn(manager: AudioManager): Boolean = manager.isBluetoothScoOn

    companion object {
        private const val TAG = "VoiceChangerEngine"
        private const val SAMPLE_RATE = 48_000
        // 256 frames = 5.3 ms at 48 kHz (within the 128-256 low-latency
        // budget; was 512 = 10.7 ms). HAL buffers below are
        // max(device minimum, 2 chunks) — the device minimum can still
        // dominate on real hardware, the chunk is what we control.
        private const val CHUNK_FRAMES = 256
        private const val WAV_HEADER_BYTES = 44
        /** 10 minutes of 48 kHz 16-bit mono. */
        private const val MAX_CLIP_BYTES = 48_000L * 2L * 600L
    }
}
