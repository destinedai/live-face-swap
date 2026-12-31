package com.destinedai.livefaceswap

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.util.Log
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
    @Volatile
    var audioTap: ((samples: FloatArray, count: Int, samplesBefore: Long) -> Unit)? = null

    /**
     * When true the changed voice is not played through the speaker (used
     * while video recording, to prevent feedback into the microphone). The
     * tap and clip recording still receive the audio.
     */
    @Volatile
    var monitorMuted: Boolean = false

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

    fun applyCustom(pitchSemitones: Double, formantRatio: Double) {
        pitchShifter.setSettings(pitchSemitones, formantRatio, brightness = 0.0, tremorDepth = 0.0)
    }

    /**
     * Starts live voice changing. Caller must already hold RECORD_AUDIO
     * permission. Returns false if the audio path could not be opened.
     */
    @SuppressLint("MissingPermission") // checked by caller before enabling
    fun start(): Boolean {
        if (running) return true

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
                .setBufferSizeInBytes(maxOf(minTrackBuffer, CHUNK_FRAMES * 4 * 4))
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

        // Echo cancellation / noise suppression when the device provides them.
        val echoCanceler = try {
            if (AcousticEchoCanceler.isAvailable()) {
                AcousticEchoCanceler.create(record.audioSessionId)?.apply { enabled = true }
            } else null
        } catch (t: Throwable) {
            Log.w(TAG, "Echo canceller unavailable", t); null
        }
        val noiseSuppressor = try {
            if (NoiseSuppressor.isAvailable()) {
                NoiseSuppressor.create(record.audioSessionId)?.apply { enabled = true }
            } else null
        } catch (t: Throwable) {
            Log.w(TAG, "Noise suppressor unavailable", t); null
        }

        requestAudioFocus()
        totalSamplesProduced = 0L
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
                    .setBufferSizeInBytes(maxOf(minBuffer, CHUNK_FRAMES * 4 * 4))
                    .build()
                if (record.state == AudioRecord.STATE_INITIALIZED) return record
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
        try {
            record.startRecording()
            track.play()
            while (running) {
                val read = record.read(input, 0, CHUNK_FRAMES, AudioRecord.READ_BLOCKING)
                if (read <= 0) {
                    if (read == AudioRecord.ERROR_INVALID_OPERATION ||
                        read == AudioRecord.ERROR_BAD_VALUE
                    ) break
                    continue
                }
                pitchShifter.process(input, output, read)
                writeClipSamples(output, read)
                audioTap?.invoke(output, read, totalSamplesProduced)
                totalSamplesProduced += read
                if (monitorMuted) continue
                var written = 0
                while (written < read && running) {
                    val result = track.write(
                        output, written, read - written, AudioTrack.WRITE_BLOCKING
                    )
                    if (result <= 0) break
                    written += result
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Voice audio loop failed", t)
        } finally {
            try { record.stop() } catch (_: Throwable) {}
            try { track.stop() } catch (_: Throwable) {}
            record.release()
            track.release()
            finishClipFile(clipFile)
            clipFile = null
        }
    }

    /** Stops live voice changing and releases audio focus/mode. */
    fun stop() {
        if (!running) return
        running = false
        try {
            audioThread?.join(600)
        } catch (_: InterruptedException) {
        }
        audioThread = null
        abandonAudioFocus()
    }

    // --- Voice clip recording -------------------------------------------------

    /** Starts recording the changed voice to a WAV file in the cache dir. */
    fun startClipRecording(): Boolean {
        if (!running || clipFile != null) return false
        return try {
            val file = File(context.cacheDir, "voice_clip_${System.currentTimeMillis()}.wav")
            clipStream = FileOutputStream(file)
            clipBytesWritten = 0
            // Placeholder header, patched with real sizes when finished.
            clipStream?.write(ByteArray(WAV_HEADER_BYTES))
            clipFile = file
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Clip recording start failed", t)
            false
        }
    }

    /** Stops clip recording and returns the finished WAV file (or null). */
    fun stopClipRecording(): File? {
        val file = clipFile ?: return null
        clipFile = null
        finishClipFile(file)
        return if (file.exists() && file.length() > WAV_HEADER_BYTES) file else null
    }

    private val clipBuffer: ByteBuffer =
        ByteBuffer.allocate(CHUNK_FRAMES * 2).order(ByteOrder.LITTLE_ENDIAN)

    private fun writeClipSamples(samples: FloatArray, count: Int) {
        val stream = clipStream ?: return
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

    @Synchronized
    private fun finishClipFile(file: File?) {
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

    private fun requestAudioFocus() {
        try {
            val manager = context.getSystemService(AudioManager::class.java) ?: return
            audioManager = manager
            previousAudioMode = manager.mode
            manager.mode = AudioManager.MODE_IN_COMMUNICATION
            val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .build()
            focusRequest = request
            manager.requestAudioFocus(request)
        } catch (t: Throwable) {
            Log.w(TAG, "Audio focus request failed", t)
        }
    }

    private fun abandonAudioFocus() {
        try {
            focusRequest?.let { audioManager?.abandonAudioFocusRequest(it) }
            audioManager?.mode = previousAudioMode
        } catch (t: Throwable) {
            Log.w(TAG, "Audio focus release failed", t)
        }
        focusRequest = null
    }

    companion object {
        private const val TAG = "VoiceChangerEngine"
        private const val SAMPLE_RATE = 48_000
        private const val CHUNK_FRAMES = 512
        private const val WAV_HEADER_BYTES = 44
    }
}
