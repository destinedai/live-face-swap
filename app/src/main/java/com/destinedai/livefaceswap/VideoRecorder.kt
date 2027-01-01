package com.destinedai.livefaceswap

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLUtils
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.concurrent.thread

/**
 * Records MP4 video with the swapped face composited and the changed voice
 * as the audio track.
 *
 * Architecture — chosen for speed and reliability, and to leave the working
 * preview pipeline completely untouched:
 *
 *  - The camera preview and face overlay keep running exactly as in v1
 *    (CameraX PreviewView + Canvas mesh). Recording never touches them, so
 *    preview smoothness cannot regress.
 *  - The recorder runs on its own thread with an OpenGL ES context whose
 *    render target is the H.264 encoder's input surface. Each analysis
 *    frame (already upright + mirrored, 480×640) is uploaded as a texture,
 *    drawn as a full-screen quad, and the exact mesh currently shown on
 *    screen ([MeshSnapshot] from the overlay) is drawn over it with the
 *    same feathering/pose/presence alpha and colour matching. The GPU does
 *    the compositing; the CPU only copies one small frame per analysis
 *    frame (~1.2 MB memcpy, well under a millisecond).
 *  - Output short edge is 720 px, long edge follows the preview aspect
 *    (720×960 for 3:4, taller for full-screen phones), 30 fps — the
 *    480×640 analysis frame centre-cropped exactly like the FILL_CENTER
 *    preview and upscaled by the GPU, which is the honest
 *    resolution limit of the analysis stream; encoding at the preview's
 *    higher resolution would require copying GPU frames back to the CPU
 *    every frame and would hurt the smoothness she cares about most.
 *  - Audio comes from the voice-changer tap (changed voice, or natural
 *    voice when the changer is off), encoded AAC-LC 48 kHz mono and muxed
 *    with timestamps from a shared monotonic clock, offset for DSP latency.
 *  - The MP4 is written to the cache directory first and only published to
 *    the gallery (Movies/LiveFaceSwap) once finalised, so a failure or
 *    backgrounding can never leave a corrupt file in her gallery.
 */
class VideoRecorder(
    private val context: Context,
    private val meshProvider: () -> MeshSnapshot?
) {
    val stateMachine = RecordingStateMachine()

    @Volatile
    private var stopRequested = false
    private var recorderThread: Thread? = null

    // Latest camera frame, double-buffered. Written by the analyzer thread,
    // read by the recorder thread.
    private val frameLock = Any()
    private var frameBitmapA: Bitmap? = null
    private var frameBitmapB: Bitmap? = null
    private var latestFrame: Bitmap? = null
    private var latestFrameTimeNs = 0L
    private var frameSequence = 0L

    private data class AudioChunk(
        val pcm: ByteArray,
        val samplesBefore: Long,
        val sampleCount: Int
    )
    private val audioQueue = ConcurrentLinkedQueue<AudioChunk>()

    @Volatile
    private var withAudio = false
    @Volatile
    private var targetAspect = 0.75f
    @Volatile
    private var startTimeNs = 0L

    /**
     * Offers one upright camera frame. Called from the analyzer thread for
     * every frame; does nothing unless recording. Copies the frame so the
     * analyzer's bitmap pool can be reused immediately.
     */
    fun offerFrame(bitmap: Bitmap) {
        if (!stateMachine.isBusy) return
        synchronized(frameLock) {
            val target = if (latestFrame === frameBitmapA) {
                obtainBufferB(bitmap.width, bitmap.height)
            } else {
                obtainBufferA(bitmap.width, bitmap.height)
            }
            val canvas = android.graphics.Canvas(target)
            canvas.drawBitmap(bitmap, 0f, 0f, null)
            latestFrame = target
            latestFrameTimeNs = System.nanoTime()
            frameSequence++
        }
    }

    private fun obtainBufferA(width: Int, height: Int): Bitmap {
        val existing = frameBitmapA
        if (existing != null && existing.width == width && existing.height == height) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            .also { frameBitmapA = it }
    }

    private fun obtainBufferB(width: Int, height: Int): Bitmap {
        val existing = frameBitmapB
        if (existing != null && existing.width == width && existing.height == height) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            .also { frameBitmapB = it }
    }

    /**
     * Offers changed-voice samples from the voice engine tap (audio thread).
     * Copies to PCM16 and queues for the AAC encoder.
     */
    fun offerAudio(samples: FloatArray, count: Int, samplesBefore: Long) {
        if (!stateMachine.isBusy || !withAudio) return
        if (audioQueue.size > MAX_AUDIO_QUEUE) {
            // Drop oldest rather than newest: timestamps come from the
            // sample clock, so a gap stays a gap instead of shifting sync.
            audioQueue.poll()
        }
        val pcm = ByteArray(count * 2)
        for (i in 0 until count) {
            val value = (samples[i].coerceIn(-1f, 1f) * Short.MAX_VALUE).toInt()
            pcm[i * 2] = (value and 0xFF).toByte()
            pcm[i * 2 + 1] = ((value shr 8) and 0xFF).toByte()
        }
        audioQueue.add(AudioChunk(pcm, samplesBefore, count))
    }

    /**
     * Starts recording. [onStarted] fires once the encoder is running,
     * [onFinished] with the finalised MP4 in cache (or null on failure /
     * too-short recording), [onError] for user-facing failures. Callbacks
     * arrive on the recorder thread — hop to the UI thread in the caller.
     */
    fun start(
        withAudio: Boolean,
        targetAspect: Float = 0.75f,
        onStarted: () -> Unit,
        onFinished: (File?) -> Unit,
        onError: (String) -> Unit
    ): Boolean {
        if (!stateMachine.beginStart()) return false
        this.withAudio = withAudio
        this.targetAspect = targetAspect.coerceIn(0.35f, 2.85f)
        stopRequested = false
        audioQueue.clear()
        // Per-recording clocks must reset: a stale lastAudioPtsUs from the
        // previous recording forced every chunk of the next one onto a
        // +1ms staircase (sped-up, desynced audio).
        lastAudioPtsUs = -1L
        firstAudioSamplesBefore = -1L
        synchronized(frameLock) {
            latestFrame = null
            latestFrameTimeNs = 0L
            frameSequence = 0L
        }
        startTimeNs = System.nanoTime()
        recorderThread = thread(name = "video-recorder", priority = Thread.MAX_PRIORITY - 2) {
            runRecording(onStarted, onFinished, onError)
        }
        return true
    }

    /** Requests a clean stop; finalisation happens on the recorder thread. */
    fun stop() {
        if (stateMachine.beginStop()) {
            stopRequested = true
        }
    }

    val isRecording: Boolean get() = stateMachine.isRecording
    val isBusy: Boolean get() = stateMachine.isBusy

    /** Elapsed recording time for the timer UI. */
    fun elapsedMs(): Long =
        if (startTimeNs == 0L) 0L else (System.nanoTime() - startTimeNs) / 1_000_000L

    // --- Recorder thread -------------------------------------------------------

    private fun runRecording(
        onStarted: () -> Unit,
        onFinished: (File?) -> Unit,
        onError: (String) -> Unit
    ) {
        var videoCodec: MediaCodec? = null
        var audioCodec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var egl: EglCore? = null
        var renderer: GlRenderer? = null
        val outputFile = File(context.cacheDir, "recording_${System.currentTimeMillis()}.mp4")
        var success = false
        try {
            // Wait briefly for a camera frame so output orientation matches.
            val firstFrame = waitForFrame(FRAME_WAIT_MS)
            val portrait = targetAspect <= 1f
            fun evenClamped(value: Float): Int =
                ((value.toInt() / 2) * 2).coerceIn(OUTPUT_LONG_EDGE, OUTPUT_MAX_LONG_EDGE)
            val videoWidth: Int
            val videoHeight: Int
            if (portrait) {
                videoWidth = OUTPUT_SHORT_EDGE
                videoHeight = evenClamped(OUTPUT_SHORT_EDGE / targetAspect)
            } else {
                videoHeight = OUTPUT_SHORT_EDGE
                videoWidth = evenClamped(OUTPUT_SHORT_EDGE * targetAspect)
            }
            val outputAspect = videoWidth.toFloat() / videoHeight.toFloat()
            // Bitrate audit v1.4.8: 720p-class 6-14Mbps scaled,
            // 1080p-class 12-18Mbps (see recordingBitrateBps).
            val videoBitRate = recordingBitrateBps(videoWidth, videoHeight)

            val videoFormat = MediaFormat.createVideoFormat(
                MediaFormat.MIMETYPE_VIDEO_AVC, videoWidth, videoHeight
            ).apply {
                setInteger(
                    MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
                )
                setInteger(MediaFormat.KEY_BIT_RATE, videoBitRate)
                setInteger(MediaFormat.KEY_FRAME_RATE, FRAME_RATE)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, I_FRAME_INTERVAL_S)
                // BT.709 SDR tagging (API 24+ keys; minSdk 26).
                try {
                    setInteger(
                        MediaFormat.KEY_COLOR_STANDARD,
                        MediaFormat.COLOR_STANDARD_BT709
                    )
                    setInteger(
                        MediaFormat.KEY_COLOR_TRANSFER,
                        MediaFormat.COLOR_TRANSFER_SDR_VIDEO
                    )
                    setInteger(
                        MediaFormat.KEY_COLOR_RANGE,
                        MediaFormat.COLOR_RANGE_LIMITED
                    )
                } catch (t: Throwable) {
                    // Encoder rejects colour keys: record untagged
                    // rather than failing the recording.
                }
            }
            videoCodec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            videoCodec.configure(videoFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val inputSurface = videoCodec.createInputSurface()
            videoCodec.start()

            if (withAudio) {
                val audioFormat = MediaFormat.createAudioFormat(
                    MediaFormat.MIMETYPE_AUDIO_AAC, AUDIO_SAMPLE_RATE, 1
                ).apply {
                    setInteger(MediaFormat.KEY_BIT_RATE, AUDIO_BIT_RATE)
                    setInteger(
                        MediaFormat.KEY_AAC_PROFILE,
                        MediaCodecInfo.CodecProfileLevel.AACObjectLC
                    )
                    setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16_384)
                }
                audioCodec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
                audioCodec.configure(audioFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                audioCodec.start()
            }

            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            val sink = MuxerSink(muxer, expectAudio = withAudio)

            egl = EglCore(inputSurface)
            egl.makeCurrent()
            renderer = GlRenderer()
            renderer.setViewport(videoWidth, videoHeight)

            stateMachine.markRecording()
            // startTimeNs stays at the start() call: resetting it here made
            // already-queued frames/audio pre-date zero and clamp onto a
            // fake staircase. Encoder setup time is part of both tracks.
            onStarted()

            var lastRenderedSequence = -1L
            var lastVideoPtsUs = -1L
            var lastRenderNs = 0L
            var audioEosSent = false

            while (!stopRequested) {
                val nowNs = System.nanoTime()
                val frame: Bitmap?
                val frameTimeNs: Long
                val sequence: Long
                synchronized(frameLock) {
                    frame = latestFrame
                    frameTimeNs = latestFrameTimeNs
                    sequence = frameSequence
                }
                val frameDue = sequence != lastRenderedSequence
                val repeatDue = nowNs - lastRenderNs >= FRAME_INTERVAL_NS
                if (frame != null && (frameDue || repeatDue)) {
                    // Copy under the lock: the analyzer alternates two
                    // buffers and can overwrite this one mid-GL-upload,
                    // tearing the recorded frame.
                    val frameCopy = synchronized(frameLock) {
                        val copy = obtainRenderBuffer(frame.width, frame.height)
                        android.graphics.Canvas(copy).drawBitmap(frame, 0f, 0f, null)
                        copy
                    }
                    val frameAspect = frameCopy.width.toFloat() / frameCopy.height.toFloat()
                    renderer.draw(
                        frameCopy,
                        meshProvider(),
                        centerCropRect(frameAspect, outputAspect)
                    )
                    var ptsUs = (frameTimeNs - startTimeNs) / 1000L
                    if (!frameDue) ptsUs = (nowNs - startTimeNs) / 1000L
                    // v1.4.9 PTS guardrail: monotonic, bounded step
                    // (thermal step-down must not jitter cadence).
                    ptsUs = guardedPtsUs(ptsUs, lastVideoPtsUs)
                    lastVideoPtsUs = ptsUs
                    EGLExt.eglPresentationTimeANDROID(
                        egl.display, egl.surface, ptsUs * 1000L
                    )
                    egl.swapBuffers()
                    lastRenderedSequence = sequence
                    lastRenderNs = nowNs
                }
                drainEncoder(videoCodec, sink, isAudio = false, endOfStream = false)
                if (audioCodec != null) {
                    feedAudioEncoder(audioCodec)
                    drainEncoder(audioCodec, sink, isAudio = true, endOfStream = false)
                }
                if (!frameDue) Thread.sleep(4)
            }

            // Finalise: EOS on both encoders, drain to completion.
            try {
                videoCodec.signalEndOfInputStream()
            } catch (t: Throwable) {
                Log.w(TAG, "signalEndOfInputStream failed", t)
            }
            if (audioCodec != null && !audioEosSent) {
                feedAudioEncoder(audioCodec)
                queueAudioEos(audioCodec)
                audioEosSent = true
            }
            drainEncoder(videoCodec, sink, isAudio = false, endOfStream = true)
            if (audioCodec != null) {
                drainEncoder(audioCodec, sink, isAudio = true, endOfStream = true)
            }
            success = sink.muxerStarted && outputFile.length() > MIN_VALID_MP4_BYTES
        } catch (t: Throwable) {
            Log.e(TAG, "Recording failed", t)
            stateMachine.markError()
            onError(t.message ?: "Recording failed")
        } finally {
            try { renderer?.release() } catch (_: Throwable) {}
            try { egl?.release() } catch (_: Throwable) {}
            try { videoCodec?.stop() } catch (_: Throwable) {}
            try { videoCodec?.release() } catch (_: Throwable) {}
            try { audioCodec?.stop() } catch (_: Throwable) {}
            try { audioCodec?.release() } catch (_: Throwable) {}
            try { muxer?.stop() } catch (_: Throwable) {}
            try { muxer?.release() } catch (_: Throwable) {}
            if (stateMachine.state != RecordingState.ERROR) stateMachine.markIdle()
            if (success) {
                onFinished(outputFile)
            } else {
                outputFile.delete()
                onFinished(null)
            }
        }
    }

    private fun waitForFrame(timeoutMs: Long): Bitmap? {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            synchronized(frameLock) { latestFrame?.let { return it } }
            Thread.sleep(20)
        }
        return null
    }

    private var lastAudioPtsUs = -1L
    private var firstAudioSamplesBefore = -1L
    private var renderBuffer: Bitmap? = null

    private fun obtainRenderBuffer(width: Int, height: Int): Bitmap {
        val existing = renderBuffer
        if (existing != null && existing.width == width && existing.height == height) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            .also { renderBuffer = it }
    }

    private fun feedAudioEncoder(codec: MediaCodec) {
        while (true) {
            val chunk = audioQueue.peek() ?: return
            val inputIndex = codec.dequeueInputBuffer(0)
            if (inputIndex < 0) return
            audioQueue.poll()
            val buffer = codec.getInputBuffer(inputIndex) ?: continue
            buffer.clear()
            val toWrite = minOf(chunk.pcm.size, buffer.remaining())
            buffer.put(chunk.pcm, 0, toWrite)
            // Sample-clock PTS (see SwapLogic.audioChunkPtsUs): exact chunk
            // spacing regardless of thread arrival jitter.
            if (firstAudioSamplesBefore < 0L) {
                firstAudioSamplesBefore = chunk.samplesBefore
            }
            val ptsUs = audioChunkPtsUs(
                samplesBefore = chunk.samplesBefore,
                firstSamplesBefore = firstAudioSamplesBefore,
                sampleRate = AUDIO_SAMPLE_RATE,
                latencyCompensationUs = AUDIO_LATENCY_COMPENSATION_US,
                lastPtsUs = lastAudioPtsUs,
                chunkSamples = chunk.sampleCount
            )
            lastAudioPtsUs = ptsUs
            codec.queueInputBuffer(inputIndex, 0, toWrite, ptsUs, 0)
        }
    }

    private fun queueAudioEos(codec: MediaCodec) {
        val inputIndex = codec.dequeueInputBuffer(10_000)
        if (inputIndex >= 0) {
            val ptsUs = maxOf(0L, lastAudioPtsUs + 1000L)
            codec.queueInputBuffer(
                inputIndex, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM
            )
        }
    }

    private fun drainEncoder(
        codec: MediaCodec,
        sink: MuxerSink,
        isAudio: Boolean,
        endOfStream: Boolean
    ) {
        val info = MediaCodec.BufferInfo()
        var eosSpins = 0
        while (true) {
            val timeoutUs = if (endOfStream) 10_000L else 0L
            val outputIndex = codec.dequeueOutputBuffer(info, timeoutUs)
            when {
                outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream) return
                    // During EOS drain, keep waiting briefly; the loop exits
                    // on the EOS flag. A bounded spin avoids hanging forever
                    // on a broken encoder.
                    if (++eosSpins > MAX_EOS_SPINS) return
                }
                outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    sink.onFormat(codec.outputFormat, isAudio)
                }
                outputIndex >= 0 -> {
                    val buffer = codec.getOutputBuffer(outputIndex)
                    if (buffer != null && info.size > 0 &&
                        info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0
                    ) {
                        buffer.position(info.offset)
                        buffer.limit(info.offset + info.size)
                        sink.write(buffer, info, isAudio)
                    }
                    codec.releaseOutputBuffer(outputIndex, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                }
                else -> if (!endOfStream) return
            }
        }
    }

    /** Starts the muxer once all track formats are known; queues early samples. */
    private class MuxerSink(
        private val muxer: MediaMuxer,
        private val expectAudio: Boolean
    ) {
        private var videoTrack = -1
        private var audioTrack = -1
        var muxerStarted = false
            private set
        private data class Pending(
            val isAudio: Boolean,
            val data: ByteBuffer,
            val info: MediaCodec.BufferInfo
        )
        private val pending = mutableListOf<Pending>()

        fun onFormat(format: MediaFormat, isAudio: Boolean) {
            if (isAudio) {
                if (audioTrack < 0) audioTrack = muxer.addTrack(format)
            } else {
                if (videoTrack < 0) videoTrack = muxer.addTrack(format)
            }
            maybeStart()
        }

        private fun maybeStart() {
            if (muxerStarted) return
            if (videoTrack < 0) return
            if (expectAudio && audioTrack < 0) return
            muxer.start()
            muxerStarted = true
            for (sample in pending) writeNow(sample)
            pending.clear()
        }

        fun write(buffer: ByteBuffer, info: MediaCodec.BufferInfo, isAudio: Boolean) {
            val copy = ByteBuffer.allocateDirect(info.size)
            copy.put(buffer)
            copy.flip()
            val infoCopy = MediaCodec.BufferInfo().apply {
                set(0, info.size, info.presentationTimeUs, info.flags)
            }
            val sample = Pending(isAudio, copy, infoCopy)
            if (muxerStarted) {
                writeNow(sample)
            } else if (pending.size < MAX_PENDING_SAMPLES) {
                pending.add(sample)
            } else {
                Log.w(TAG, "Muxer not started; dropping sample to bound memory")
            }
        }

        private fun writeNow(sample: Pending) {
            val track = if (sample.isAudio) audioTrack else videoTrack
            if (track < 0) return
            try {
                muxer.writeSampleData(track, sample.data, sample.info)
            } catch (t: Throwable) {
                Log.w(TAG, "Muxer write failed", t)
            }
        }

        companion object {
            private const val TAG = "VideoRecorder"
            private const val MAX_PENDING_SAMPLES = 600
        }
    }

    /** Minimal EGL14 wrapper around the encoder input surface. */
    private class EglCore(surface: android.view.Surface) {
        val display: EGLDisplay
        val surface: EGLSurface
        private val context: EGLContext

        init {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            check(display != EGL14.EGL_NO_DISPLAY) { "No EGL display" }
            val version = IntArray(2)
            check(EGL14.eglInitialize(display, version, 0, version, 1)) { "EGL init failed" }
            val configAttribs = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGLExt.EGL_RECORDABLE_ANDROID, 1,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfigs = IntArray(1)
            check(
                EGL14.eglChooseConfig(
                    display, configAttribs, 0, configs, 0, 1, numConfigs, 0
                ) && numConfigs[0] > 0
            ) { "No EGL config" }
            val contextAttribs = intArrayOf(
                EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE
            )
            context = EGL14.eglCreateContext(
                display, configs[0], EGL14.EGL_NO_CONTEXT, contextAttribs, 0
            )
            check(context != EGL14.EGL_NO_CONTEXT) { "EGL context failed" }
            val surfaceAttribs = intArrayOf(EGL14.EGL_NONE)
            this.surface = EGL14.eglCreateWindowSurface(
                display, configs[0], surface, surfaceAttribs, 0
            )
            check(this.surface != EGL14.EGL_NO_SURFACE) { "EGL surface failed" }
        }

        fun makeCurrent() {
            check(EGL14.eglMakeCurrent(display, surface, surface, context)) {
                "eglMakeCurrent failed"
            }
        }

        fun swapBuffers() {
            EGL14.eglSwapBuffers(display, surface)
        }

        fun release() {
            EGL14.eglMakeCurrent(
                display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT
            )
            EGL14.eglDestroySurface(display, surface)
            EGL14.eglDestroyContext(display, context)
            EGL14.eglTerminate(display)
        }
    }

    /**
     * GL renderer: camera quad + warped face mesh, mirroring the on-screen
     * overlay exactly (same snapshot, same alpha, same colour match).
     */
    private class GlRenderer {
        private val quadProgram: Int
        private val meshProgram: Int
        private val cameraTexture: Int
        private var sourceTexture: Int = 0
        private var sourceBitmapIdentity: Bitmap? = null
        private var hairTexture: Int = 0
        private var hairBitmapIdentity: Bitmap? = null
        private var grainFrame = 0
        private val hairPositions: FloatBuffer =
            ByteBuffer.allocateDirect(4 * 2 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val hairTexCoords: FloatBuffer =
            ByteBuffer.allocateDirect(4 * 2 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val hairAlphas: FloatBuffer =
            ByteBuffer.allocateDirect(4 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val hairIndices: ShortBuffer =
            ByteBuffer.allocateDirect(6 * 2).order(ByteOrder.nativeOrder()).asShortBuffer()
        private var cameraTextureWidth = 0
        private var cameraTextureHeight = 0

        private val quadPositions: FloatBuffer = floatBufferOf(
            -1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f
        )
        // Bitmap rows are top-down; GL texture v=0 is the first row uploaded
        // via GLUtils, so v must flip for the image to appear upright.
        private val quadTexCoords: FloatBuffer = floatBufferOf(
            0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f
        )

        private val meshPositions: FloatBuffer =
            ByteBuffer.allocateDirect((FaceMesh.VERTEX_COUNT + 108) * 2 * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val meshTexCoords: FloatBuffer =
            ByteBuffer.allocateDirect((FaceMesh.VERTEX_COUNT + 108) * 2 * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val meshAlphas: FloatBuffer =
            ByteBuffer.allocateDirect((FaceMesh.VERTEX_COUNT + 108) * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val meshShades: FloatBuffer =
            ByteBuffer.allocateDirect((FaceMesh.VERTEX_COUNT + 108) * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val hairShades: FloatBuffer =
            ByteBuffer.allocateDirect(4 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val meshIndices: ShortBuffer =
            ByteBuffer.allocateDirect((FaceMesh.TRIANGLES.size + 36 * 18) * 2)
                .order(ByteOrder.nativeOrder()).asShortBuffer()

        init {
            quadProgram = buildProgram(QUAD_VERTEX_SHADER, QUAD_FRAGMENT_SHADER)
            meshProgram = buildProgram(MESH_VERTEX_SHADER, MESH_FRAGMENT_SHADER)
            val textures = IntArray(1)
            GLES20.glGenTextures(1, textures, 0)
            cameraTexture = textures[0]
            setupTexture(cameraTexture)
            GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        }

        fun setViewport(width: Int, height: Int) {
            GLES20.glViewport(0, 0, width, height)
        }

        fun draw(frame: Bitmap, mesh: MeshSnapshot?, crop: FloatArray) {
            GLES20.glClearColor(0f, 0f, 0f, 1f)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)

            // Camera frame quad.
            GLES20.glDisable(GLES20.GL_BLEND)
            GLES20.glUseProgram(quadProgram)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, cameraTexture)
            if (frame.width == cameraTextureWidth && frame.height == cameraTextureHeight) {
                GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, frame)
            } else {
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, frame, 0)
                cameraTextureWidth = frame.width
                cameraTextureHeight = frame.height
            }
            // Centre-crop the camera texture to the preview framing.
            // GL v is flipped for top-down bitmaps (see quadTexCoords).
            val cropLeft = crop[0]
            val cropTop = crop[1]
            val cropRight = crop[0] + crop[2]
            val cropBottom = crop[1] + crop[3]
            quadTexCoords.clear()
            // v = row fraction from top (GLUtils uploads top row at v=0):
            // bottom vertices sample cropBottom, top sample cropTop.
            // v1.4.4 inverted this and recorded upside down.
            quadTexCoords.put(glQuadTexCoords(crop))
            quadTexCoords.flip()
            bindAttrib(quadProgram, "aPosition", quadPositions, 2)
            bindAttrib(quadProgram, "aTexCoord", quadTexCoords, 2)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(quadProgram, "uTexture"), 0)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            unbindAttribs(quadProgram, "aPosition", "aTexCoord")

            // Swapped face mesh over the top.
            if (mesh == null || mesh.indices.isEmpty()) return
            if (mesh.sourceBitmap !== sourceBitmapIdentity) {
                if (sourceTexture == 0) {
                    val textures = IntArray(1)
                    GLES20.glGenTextures(1, textures, 0)
                    sourceTexture = textures[0]
                    setupTexture(sourceTexture)
                }
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, sourceTexture)
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, mesh.sourceBitmap, 0)
                sourceBitmapIdentity = mesh.sourceBitmap
            }

            // Normalised frame coords -> clip space.
            meshPositions.clear()
            var i = 0
            while (i < mesh.vertices.size) {
                val croppedX = (mesh.vertices[i] - crop[0]) / crop[2]
                val croppedY = (mesh.vertices[i + 1] - crop[1]) / crop[3]
                meshPositions.put(croppedX * 2f - 1f)
                meshPositions.put(1f - croppedY * 2f)
                i += 2
            }
            meshPositions.flip()
            meshTexCoords.clear()
            // v identical to preview normalised UV (row fraction from top).
            // v1.4.4 flipped v, sampling clothing onto the face.
            i = 0
            while (i < mesh.texCoords.size) {
                val uv = glMeshTexCoord(mesh.texCoords[i], mesh.texCoords[i + 1])
                meshTexCoords.put(uv[0])
                meshTexCoords.put(uv[1])
                i += 2
            }
            meshTexCoords.flip()
            meshAlphas.clear()
            meshAlphas.put(mesh.alphas)
            meshAlphas.flip()
            meshShades.clear()
            if (mesh.shades.size == mesh.alphas.size) {
                meshShades.put(mesh.shades)
            } else {
                repeat(mesh.alphas.size) { meshShades.put(1f) }
            }
            meshShades.flip()
            meshIndices.clear()
            meshIndices.put(mesh.indices)
            meshIndices.flip()

            GLES20.glEnable(GLES20.GL_BLEND)
            GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
            // Hair layer under the mesh, same transform as on screen.
            val hair = mesh.hairBitmap
            if (hair != null && !hair.isRecycled && mesh.hairAlpha > 0.01f &&
                mesh.hairWidth > 0f && mesh.hairHeight > 0f
            ) {
                if (hair !== hairBitmapIdentity) {
                    if (hairTexture == 0) {
                        val textures = IntArray(1)
                        GLES20.glGenTextures(1, textures, 0)
                        hairTexture = textures[0]
                        setupTexture(hairTexture)
                    }
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, hairTexture)
                    GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, hair, 0)
                    hairBitmapIdentity = hair
                }
                val cx = (mesh.hairCentreX - crop[0]) / crop[2]
                val cy = (mesh.hairCentreY - crop[1]) / crop[3]
                val hw = mesh.hairWidth / crop[2] / 2f
                val hh = mesh.hairHeight / crop[3] / 2f
                val roll = Math.toRadians(mesh.hairRollDeg.toDouble())
                val cosR = kotlin.math.cos(roll).toFloat()
                val sinR = kotlin.math.sin(roll).toFloat()
                hairPositions.clear()
                for ((dx, dy) in listOf(-hw to -hh, hw to -hh, -hw to hh, hw to hh)) {
                    val rx = cx + dx * cosR - dy * sinR
                    val ry = cy + dx * sinR + dy * cosR
                    hairPositions.put(rx * 2f - 1f)
                    hairPositions.put(1f - ry * 2f)
                }
                hairPositions.flip()
                hairTexCoords.clear()
                hairTexCoords.put(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f))
                hairTexCoords.flip()
                hairAlphas.clear()
                repeat(4) { hairAlphas.put(mesh.hairAlpha) }
                hairAlphas.flip()
                hairIndices.clear()
                hairIndices.put(shortArrayOf(0, 1, 2, 1, 3, 2))
                hairIndices.flip()
                GLES20.glUseProgram(meshProgram)
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, hairTexture)
                bindAttrib(meshProgram, "aPosition", hairPositions, 2)
                bindAttrib(meshProgram, "aTexCoord", hairTexCoords, 2)
                bindAttrib(meshProgram, "aAlpha", hairAlphas, 1)
                hairShades.clear(); repeat(4) { hairShades.put(1f) }; hairShades.flip()
                bindAttrib(meshProgram, "aShade", hairShades, 1)
                GLES20.glUniform1f(GLES20.glGetUniformLocation(meshProgram, "uGrain"), 0f)
                GLES20.glUniform1i(GLES20.glGetUniformLocation(meshProgram, "uTexture"), 0)
                GLES20.glUniform3f(
                    GLES20.glGetUniformLocation(meshProgram, "uColourScale"),
                    1f, 1f, 1f
                )
                GLES20.glUniform3f(
                    GLES20.glGetUniformLocation(meshProgram, "uColourOffset"),
                    0f, 0f, 0f
                )
                GLES20.glDrawElements(
                    GLES20.GL_TRIANGLES, 6, GLES20.GL_UNSIGNED_SHORT, hairIndices
                )
                unbindAttribs(meshProgram, "aPosition", "aTexCoord", "aAlpha", "aShade")
            }
            GLES20.glUseProgram(meshProgram)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, sourceTexture)
            bindAttrib(meshProgram, "aPosition", meshPositions, 2)
            bindAttrib(meshProgram, "aTexCoord", meshTexCoords, 2)
            bindAttrib(meshProgram, "aAlpha", meshAlphas, 1)
            bindAttrib(meshProgram, "aShade", meshShades, 1)
            GLES20.glUniform1f(
                GLES20.glGetUniformLocation(meshProgram, "uGrain"), mesh.grain
            )
            grainFrame++
            GLES20.glUniform1f(
                GLES20.glGetUniformLocation(meshProgram, "uGrainSeed"),
                (grainFrame % 240).toFloat()
            )
            GLES20.glUniform1i(GLES20.glGetUniformLocation(meshProgram, "uTexture"), 0)
            GLES20.glUniform3f(
                GLES20.glGetUniformLocation(meshProgram, "uColourScale"),
                mesh.colourScaleR, mesh.colourScaleG, mesh.colourScaleB
            )
            GLES20.glUniform3f(
                    GLES20.glGetUniformLocation(meshProgram, "uColourOffset"),
                    mesh.colourOffsetR / 255f, mesh.colourOffsetG / 255f,
                    mesh.colourOffsetB / 255f
                )
            GLES20.glDrawElements(
                GLES20.GL_TRIANGLES, mesh.indices.size,
                GLES20.GL_UNSIGNED_SHORT, meshIndices
            )
            unbindAttribs(meshProgram, "aPosition", "aTexCoord", "aAlpha", "aShade")
            GLES20.glDisable(GLES20.GL_BLEND)
        }

        fun release() {
            GLES20.glDeleteProgram(quadProgram)
            GLES20.glDeleteProgram(meshProgram)
            val textures = intArrayOf(cameraTexture, sourceTexture, hairTexture)
            GLES20.glDeleteTextures(3, textures, 0)
        }

        private fun setupTexture(texture: Int) {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
            GLES20.glTexParameteri(
                GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR
            )
            GLES20.glTexParameteri(
                GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR
            )
            GLES20.glTexParameteri(
                GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE
            )
            GLES20.glTexParameteri(
                GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE
            )
        }

        private fun bindAttrib(program: Int, name: String, buffer: FloatBuffer, size: Int) {
            val location = GLES20.glGetAttribLocation(program, name)
            if (location < 0) return
            buffer.position(0)
            GLES20.glEnableVertexAttribArray(location)
            GLES20.glVertexAttribPointer(location, size, GLES20.GL_FLOAT, false, 0, buffer)
        }

        private fun unbindAttribs(program: Int, vararg names: String) {
            for (name in names) {
                val location = GLES20.glGetAttribLocation(program, name)
                if (location >= 0) GLES20.glDisableVertexAttribArray(location)
            }
        }

        private fun buildProgram(vertexShader: String, fragmentShader: String): Int {
            fun compile(type: Int, source: String): Int {
                val shader = GLES20.glCreateShader(type)
                GLES20.glShaderSource(shader, source)
                GLES20.glCompileShader(shader)
                val status = IntArray(1)
                GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
                check(status[0] != 0) {
                    "Shader compile failed: ${GLES20.glGetShaderInfoLog(shader)}"
                }
                return shader
            }
            val program = GLES20.glCreateProgram()
            GLES20.glAttachShader(program, compile(GLES20.GL_VERTEX_SHADER, vertexShader))
            GLES20.glAttachShader(program, compile(GLES20.GL_FRAGMENT_SHADER, fragmentShader))
            GLES20.glLinkProgram(program)
            val status = IntArray(1)
            GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0)
            check(status[0] != 0) { "Program link failed: ${GLES20.glGetProgramInfoLog(program)}" }
            return program
        }

        companion object {
            private fun floatBufferOf(vararg values: Float): FloatBuffer =
                ByteBuffer.allocateDirect(values.size * 4)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer()
                    .apply { put(values); position(0) }

            private const val QUAD_VERTEX_SHADER = """
                attribute vec2 aPosition;
                attribute vec2 aTexCoord;
                varying vec2 vTexCoord;
                void main() {
                    gl_Position = vec4(aPosition, 0.0, 1.0);
                    vTexCoord = aTexCoord;
                }
            """
            private const val QUAD_FRAGMENT_SHADER = """
                #ifdef GL_FRAGMENT_PRECISION_HIGH
                precision highp float;
                #else
                precision mediump float;
                #endif
                uniform sampler2D uTexture;
                varying vec2 vTexCoord;
                void main() {
                    gl_FragColor = texture2D(uTexture, vTexCoord);
                }
            """
            private const val MESH_VERTEX_SHADER = """
                attribute vec2 aPosition;
                attribute vec2 aTexCoord;
                attribute float aAlpha;
                attribute float aShade;
                varying vec2 vTexCoord;
                varying float vAlpha;
                varying float vShade;
                void main() {
                    gl_Position = vec4(aPosition, 0.0, 1.0);
                    vTexCoord = aTexCoord;
                    vAlpha = aAlpha;
                    vShade = aShade;
                }
            """
            private const val MESH_FRAGMENT_SHADER = """
                #ifdef GL_FRAGMENT_PRECISION_HIGH
                precision highp float;
                #else
                precision mediump float;
                #endif
                uniform sampler2D uTexture;
                uniform vec3 uColourScale;
                uniform vec3 uColourOffset;
                uniform float uGrain;
                uniform float uGrainSeed;
                varying vec2 vTexCoord;
                varying float vAlpha;
                varying float vShade;
                void main() {
                    vec4 colour = texture2D(uTexture, vTexCoord);
                    // Respect texture alpha: transparent matte pixels are
                    // premultiplied black; ignoring colour.a drew them as
                    // an opaque black rectangle (v1.4.4 phone proof).
                    vec3 rgb = colour.rgb / max(colour.a, 0.004);
                    vec3 lit = (rgb * uColourScale + uColourOffset) * vShade;
                    // Grain v1.4.8: sigma 1.5-4/255, 1.5px cells,
                    // per-frame seed, midtone weight 4L(1-L) so grain
                    // hides in shadows/highlights like camera noise.
                    vec2 cell = floor(gl_FragCoord.xy / 1.5);
                    float hash = fract(sin(dot(cell + uGrainSeed,
                        vec2(12.9898, 78.233))) * 43758.5453);
                    float lum = dot(clamp(lit, 0.0, 1.0),
                        vec3(0.299, 0.587, 0.114));
                    lit += (hash - 0.5) * uGrain * 4.0 * lum * (1.0 - lum);
                    gl_FragColor = vec4(lit, colour.a * vAlpha);
                }
            """
        }
    }

    companion object {
        private const val TAG = "VideoRecorder"
        private const val OUTPUT_SHORT_EDGE = 720
        private const val OUTPUT_LONG_EDGE = 960
        private const val OUTPUT_MAX_LONG_EDGE = 1440
        private const val FRAME_RATE = 30
        private const val FRAME_INTERVAL_NS = 33_333_333L
        private const val VIDEO_BIT_RATE = 8_000_000
        private const val I_FRAME_INTERVAL_S = 2
        private const val AUDIO_SAMPLE_RATE = 48_000
        private const val AUDIO_BIT_RATE = 128_000
        /** Voice DSP (~43 ms) + chunking; keeps lips and voice in sync. */
        private const val AUDIO_LATENCY_COMPENSATION_US = 50_000L
        private const val MAX_AUDIO_QUEUE = 400
        private const val FRAME_WAIT_MS = 2_000L
        private const val MIN_VALID_MP4_BYTES = 10_000L
        private const val MAX_EOS_SPINS = 300
    }
}
