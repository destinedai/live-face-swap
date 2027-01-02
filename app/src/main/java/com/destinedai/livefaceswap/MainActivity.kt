package com.destinedai.livefaceswap

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.media.MediaMetadataRetriever
import android.os.Handler
import android.os.SystemClock
import android.os.Looper
import android.os.StatFs
import android.view.HapticFeedbackConstants
import android.animation.ValueAnimator
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.widget.ImageView
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import androidx.exifinterface.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.ImageButton
import android.widget.Switch
import android.view.ViewOutlineProvider
import android.graphics.Outline
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.ZoomState
import androidx.lifecycle.LiveData
import androidx.lifecycle.Observer
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Live Face Swap — a real-time, on-device face swap camera.
 *
 * Flow: upload a clear front-facing photo → the AI recognises the face in it →
 * that face is swapped live onto the camera face and syncs with movement and
 * expressions (mouth, blinking, smiling, head turns). Everything runs on the
 * phone with the bundled MediaPipe model; no photo or video leaves the device
 * and no internet connection is needed.
 */
class MainActivity : ComponentActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: FaceSwapOverlayView
    private lateinit var statusText: TextView
    private lateinit var enableCameraButton: Button
    private lateinit var swapToggleButton: ImageButton
    private lateinit var settingsOverlay: View
    private lateinit var settingsSheet: View
    private lateinit var voiceSwitch: Switch
    private lateinit var swapSwitch: Switch
    private lateinit var faceButton: View
    private lateinit var faceThumbnail: ImageView
    private lateinit var faceIcon: ImageView
    private lateinit var faceHint: View
    private lateinit var shutterButton: View
    private lateinit var shutterInner: View
    private lateinit var modePhoto: TextView
    private lateinit var modeVideo: TextView
    private var videoMode = true
    private var voiceEnabled = false
    private var suppressSwitchEvents = false
    private var faceLockedAnnounced = false
    private val statusHandler = Handler(Looper.getMainLooper())
    private val hideStatusRunnable = Runnable {
        statusText.animate().alpha(0f).setDuration(350L)
            .withEndAction { statusText.visibility = View.GONE }.start()
    }
    private lateinit var recordVoiceButton: Button
    private lateinit var pitchSlider: SeekBar
    private lateinit var toneSlider: SeekBar
    private val voicePresetButtons = mutableListOf<Button>()
    private var selectedVoicePreset: VoicePreset = VoicePreset.ALL[0]
    private lateinit var voiceEngine: VoiceChangerEngine
    private lateinit var videoRecorder: VideoRecorder
    private lateinit var recordingTimer: TextView
    private lateinit var lastCaptureThumbnail: ImageView
    private lateinit var shutterFlash: View
    private lateinit var torchButton: ImageButton
    private lateinit var zoomLabel: TextView
    private lateinit var zoomSlider: SeekBar
    private var zoomRatio = 1f
    private var zoomMinRatio = 1f
    private var zoomMaxRatio = 1f
    private var zoomAnimator: ValueAnimator? = null
    private var suppressZoomSlider = false
    private var zoomStateLiveData: LiveData<ZoomState>? = null
    private var zoomStateObserver: Observer<ZoomState>? = null
    private val adaptiveQuality = AdaptiveQualityController()
    private var lastAdaptiveCheckMs = 0L
    private lateinit var flipButton: ImageButton

    /** Debounces front/back flips (one rebind in flight, min interval). */
    private val cameraFlipGate = CameraFlipGate()

    /**
     * Facing to restore if the in-flight flip's bind fails; null when no
     * flip is pending or the one-shot revert has already been used, so a
     * failing revert can never loop. [flipRevertTorchOn] is the torch
     * intent to restore with it.
     */
    private var flipRevertFacing: Int? = null
    private var flipRevertTorchOn = false

    /** Incremented per accepted flip; guards the gate safety timeout. */
    private var flipSequence = 0

    /**
     * Currently bound Preview/ImageAnalysis, so a flip unbinds only
     * those two use cases instead of unbindAll() — nothing else the
     * lifecycle may hold is disturbed, and the recorder/muxer (not a
     * CameraX use case at all) keeps running across the rebind.
     */
    private var boundPreview: Preview? = null
    private var boundAnalysis: ImageAnalysis? = null
    private var camera: Camera? = null

    /**
     * Torch intent, preserved across flips: unbinding extinguishes the
     * torch, a successful back-camera bind re-enables it, and the front
     * camera hides the button without forgetting the intent.
     */
    private var torchOn = false
    private var lastCaptureUri: Uri? = null
    private var lastCaptureIsVideo = false
    private var pendingVideoRecord = false
    private var voiceWasRunningBeforeRecording = false
    private val timerHandler = Handler(Looper.getMainLooper())
    private val timerRunnable = object : Runnable {
        override fun run() {
            if (videoRecorder.isBusy) {
                recordingTimer.text = "● " + formatRecordingTime(videoRecorder.elapsedMs())
                timerHandler.postDelayed(this, 250L)
            }
        }
    }
    @Volatile private var debugFakeFace = false

    /** The swap engine (mesh-warp implementation today; see [FaceSwapEngine]). */
    private val swapEngine: FaceSwapEngine get() = overlayView

    private lateinit var landmarkerHelper: FaceLandmarkerHelper
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var backgroundExecutor: ExecutorService

    /** Photo decode/recognition only — never queued behind other work. */
    private lateinit var photoExecutor: ExecutorService

    @Volatile
    private var lensFacing = CameraSelector.LENS_FACING_FRONT

    /** Incremented on every camera bind/flip; stale frames/results dropped. */
    @Volatile private var cameraGeneration = 0
    private var cameraStarted = false
    private var modelReady = false
    private var sourceBitmap: Bitmap? = null

    /** Replaced source photos, recycled only at destroy: the recorder's GL
     *  texture/snapshot may still reference the previous bitmap. */
    private val retiredSourceBitmaps = mutableListOf<Bitmap>()

    /** True when the next picked photo is an extra angle (3/4 / side). */
    @Volatile private var pendingAnglePhoto = false

    /** Incremented per photo pick; stale decode results are discarded. */
    @Volatile private var photoGeneration = 0

    private var frameAnalyzer: CameraFrameAnalyzer? = null
    private var voiceCustomActive = false
    private var recordingErrorShown = false

    // Status state, so we only touch the UI when something actually changes.
    @Volatile
    private var cameraFaceSeen = false
    private var lastStatusRes = 0

    private val pickPhoto = registerForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) onPhotoPicked(uri)
    }

    private val requestMicPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (pendingVideoRecord) {
            pendingVideoRecord = false
            if (!granted) {
                Toast.makeText(this, R.string.recording_no_audio, Toast.LENGTH_LONG).show()
            }
            startVideoRecording(withAudio = granted)
        } else if (granted) {
            startVoiceChanger()
        } else {
            Toast.makeText(this, R.string.voice_permission_needed, Toast.LENGTH_LONG).show()
        }
    }

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            enableCameraButton.visibility = View.GONE
            startCamera()
            updateStatus()
        } else {
            enableCameraButton.visibility = View.VISIBLE
            setStatus(R.string.status_camera_permission)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        overlayView = findViewById(R.id.overlayView)
        statusText = findViewById(R.id.statusText)
        enableCameraButton = findViewById(R.id.enableCameraButton)
        swapToggleButton = findViewById(R.id.swapToggleButton)
        settingsOverlay = findViewById(R.id.settingsOverlay)
        settingsSheet = findViewById(R.id.settingsSheet)
        voiceSwitch = findViewById(R.id.voiceSwitch)
        swapSwitch = findViewById(R.id.swapSwitch)
        faceButton = findViewById(R.id.faceButton)
        faceThumbnail = findViewById(R.id.faceThumbnail)
        faceIcon = findViewById(R.id.faceIcon)
        faceHint = findViewById(R.id.faceHint)
        shutterButton = findViewById(R.id.shutterButton)
        shutterInner = findViewById(R.id.shutterInner)
        modePhoto = findViewById(R.id.modePhoto)
        modeVideo = findViewById(R.id.modeVideo)
        recordVoiceButton = findViewById(R.id.recordVoiceButton)
        pitchSlider = findViewById(R.id.pitchSlider)
        toneSlider = findViewById(R.id.toneSlider)
        voiceEngine = VoiceChangerEngine(this)
        voiceEngine.onStoppedUnexpectedly = {
            runOnUiThread {
                // Dead audio loop: UI must not stay "on" over silence.
                if (voiceEnabled) {
                    voiceEnabled = false
                    suppressSwitchEvents = true
                    voiceSwitch.isChecked = false
                    suppressSwitchEvents = false
                    recordVoiceButton.text = getString(R.string.voice_record)
                    Toast.makeText(this, R.string.voice_start_failed, Toast.LENGTH_LONG).show()
                }
            }
        }
        videoRecorder = VideoRecorder(this) { overlayView.meshSnapshot() }
        recordingTimer = findViewById(R.id.recordingTimer)
        lastCaptureThumbnail = findViewById(R.id.lastCaptureThumbnail)
        shutterFlash = findViewById(R.id.shutterFlash)
        torchButton = findViewById(R.id.torchButton)
        zoomLabel = findViewById(R.id.zoomLabel)
        zoomSlider = findViewById(R.id.zoomSlider)
        setupZoomControls()
        setupVoicePanel()
        setupCameraChrome()
        shutterButton.setOnClickListener { onShutterTapped() }
        lastCaptureThumbnail.setOnClickListener { shareLastCapture() }
        torchButton.setOnClickListener { toggleTorch() }
        val scaleDetector = ScaleGestureDetector(
            this,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                private var startRatio = 1f
                override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
                    startRatio = zoomRatio
                    zoomAnimator?.cancel()
                    return true
                }
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    applyZoom(
                        ZoomLogic.pinchZoom(
                            startRatio, detector.scaleFactor,
                            zoomMinRatio, zoomMaxRatio
                        ),
                        animate = false
                    )
                    return true
                }
            }
        )
        val gestureDetector = GestureDetector(
            this,
            object : GestureDetector.SimpleOnGestureListener() {
                override fun onDoubleTap(event: MotionEvent): Boolean {
                    applyZoom(
                        ZoomLogic.doubleTapTarget(zoomRatio, zoomMinRatio, zoomMaxRatio),
                        animate = true
                    )
                    return true
                }
                override fun onSingleTapConfirmed(event: MotionEvent): Boolean {
                    tapToFocus(event.x, event.y)
                    return true
                }
            }
        )
        overlayView.setOnTouchListener { _, event ->
            scaleDetector.onTouchEvent(event)
            gestureDetector.onTouchEvent(event)
            true
        }

        // FILL_CENTER matches the overlay's landmark mapping maths exactly.
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
        previewView.implementationMode = PreviewView.ImplementationMode.PERFORMANCE

        cameraExecutor = Executors.newSingleThreadExecutor()
        backgroundExecutor = Executors.newSingleThreadExecutor()
        photoExecutor = Executors.newSingleThreadExecutor()

        landmarkerHelper = FaceLandmarkerHelper(
            context = this,
            onLiveResult = { landmarks, zDepths, matrix, blendshapes, width, height, generation, inferenceMs ->
                if (debugFakeFace) return@FaceLandmarkerHelper
                if (generation != cameraGeneration) return@FaceLandmarkerHelper
                swapEngine.updateBlendshapes(blendshapes)
                swapEngine.updateTargetWithPose(
                    landmarks, zDepths, matrix, width, height, inferenceMs
                )
                frameAnalyzer?.setFaceRegion(landmarks)
                // Fully automatic quality: measured inference EMA drives
                // the analysis downscale, checked at most twice a second.
                val nowMs = SystemClock.uptimeMillis()
                if (nowMs - lastAdaptiveCheckMs >= 500L) {
                    lastAdaptiveCheckMs = nowMs
                    // Thermal ladder (API 30+ getThermalHeadroom):
                    // step analysis quality down before throttling
                    // makes the swap lag; perf target p95 <=26ms.
                    if (Build.VERSION.SDK_INT >= 30) {
                        try {
                            val power = getSystemService(PowerManager::class.java)
                            val headroom = power?.getThermalHeadroom(10) ?: -1f
                            if (adaptiveQuality.onThermalHeadroom(headroom, nowMs)) {
                                frameAnalyzer?.analysisScale = adaptiveQuality.scale
                                Log.i(TAG, "Thermal quality level " +
                                    "${adaptiveQuality.level} headroom $headroom")
                            }
                        } catch (t: Throwable) {
                            // Thermal API unavailable: inference EMA
                            // ladder alone still protects the budget.
                        }
                    }
                    if (adaptiveQuality.onInferenceEma(
                            landmarkerHelper.inferenceEmaMs, nowMs
                        )
                    ) {
                        frameAnalyzer?.analysisScale = adaptiveQuality.scale
                        Log.i(
                            TAG,
                            "Adaptive quality level ${adaptiveQuality.level} " +
                                "scale ${adaptiveQuality.scale} " +
                                "(inference EMA ${landmarkerHelper.inferenceEmaMs}ms)"
                        )
                    }
                }
                val seen = landmarks != null
                if (seen != cameraFaceSeen) {
                    cameraFaceSeen = seen
                    runOnUiThread { updateStatus() }
                }
            },
            onError = { message ->
                Log.e(TAG, "Landmarker error: $message")
                runOnUiThread { setStatus(R.string.status_model_failed) }
            }
        )

        faceButton.setOnClickListener {
            pendingAnglePhoto = false
            pickPhoto.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        }
        // Long-press: add a 3/4-turn or side photo of the same face. The
        // app auto-selects/blends by head turn; one photo alone still
        // fully works. Minimal, automated — no settings to manage.
        faceButton.setOnLongClickListener {
            pendingAnglePhoto = true
            setStatus(R.string.status_add_angle_photo)
            pickPhoto.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
            true
        }
        swapToggleButton.setOnClickListener { setSwapEnabled(!swapEngine.swapEnabled) }
        flipButton = findViewById(R.id.flipButton)
        flipButton.setOnClickListener { flipCamera() }
        enableCameraButton.setOnClickListener {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }

        // Warm up BOTH AI landmarkers (model load + first inference) off
        // the main thread at app start, so her first photo upload is
        // instant — decode + one inference, no model-load wait.
        backgroundExecutor.execute {
            val ok = landmarkerHelper.warmUp()
            runOnUiThread {
                modelReady = ok
                if (ok) updateStatus() else setStatus(R.string.status_model_failed)
            }
        }

        if (hasCameraPermission()) {
            startCamera()
        } else {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }
        maybeStartDebugHarness()
    }

    override fun onResume() {
        super.onResume()
        if (hasCameraPermission() && !cameraStarted) {
            enableCameraButton.visibility = View.GONE
            startCamera()
        }
    }

    override fun onPause() {
        super.onPause()
        // Finalise any recording cleanly rather than losing it.
        if (::videoRecorder.isInitialized && videoRecorder.isBusy) {
            videoRecorder.stop()
        }
        // Never keep the microphone open in the background.
        if (::voiceEngine.isInitialized && voiceEngine.isRunning) {
            voiceEngine.stop()
            recordVoiceButton.text = getString(R.string.voice_record)
            voiceEnabled = false
            suppressSwitchEvents = true
            voiceSwitch.isChecked = false
            suppressSwitchEvents = false
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::voiceEngine.isInitialized) voiceEngine.stop()
        retiredSourceBitmaps.forEach { it.recycle() }
        retiredSourceBitmaps.clear()
        landmarkerHelper.close()
        cameraExecutor.shutdown()
        backgroundExecutor.shutdown()
        photoExecutor.shutdown()
    }

    // --- Voice changer -------------------------------------------------------

    private fun setupVoicePanel() {
        val savedPreset = getSharedPreferences(PREFS, MODE_PRIVATE)
            .getString(PREF_VOICE_PRESET, null)
        selectedVoicePreset = VoicePreset.ALL.firstOrNull { it.name == savedPreset }
            ?: VoicePreset.ALL[0]
        // All eleven presets visible at once in two wrapped rows — no
        // hidden horizontal scrolling in a settings sheet.
        val presetRows = findViewById<LinearLayout>(R.id.voicePresetRows)
        val density = resources.displayMetrics.density
        for (rowPresets in VoicePreset.ALL.chunked(4)) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = (8 * density).toInt() }
            }
            for ((index, preset) in rowPresets.withIndex()) {
                val chip = Button(this).apply {
                    text = preset.name
                    isAllCaps = false
                    textSize = 12.5f
                    maxLines = 2
                    includeFontPadding = false
                    setPadding(2, 4, 2, 4)
                    layoutParams = LinearLayout.LayoutParams(
                        0, (48 * density).toInt(), 1f
                    ).apply {
                        if (index < rowPresets.lastIndex) {
                            marginEnd = (8 * density).toInt()
                        }
                    }
                    setOnClickListener {
                        selectVoicePreset(preset)
                        // Choosing a tone means she wants to hear it: turn
                        // the changer on if it was off.
                        if (!voiceEnabled || !voiceEngine.isRunning) setVoiceEnabled(true)
                    }
                }
                voicePresetButtons.add(chip)
                row.addView(chip)
            }
            presetRows.addView(row)
        }
        refreshVoicePresetChips()
        pitchSlider.progress =
            ((selectedVoicePreset.pitchSemitones + 8.0) * 10).toInt().coerceIn(0, 160)
        toneSlider.progress =
            ((selectedVoicePreset.formantRatio - 0.80) / 0.45 * 100).toInt().coerceIn(0, 100)

        val sliderListener = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                // Fine-tune to any tone: pitch -8…+8 semitones, tone 0.80…1.25.
                val pitchSemitones = pitchSlider.progress / 10.0 - 8.0
                val formant = 0.80 + toneSlider.progress / 100.0 * 0.45
                voiceCustomActive = true
                // Keep the selected preset's brightness/tremor: dragging a
                // slider must not silently strip the aged/bright character.
                voiceEngine.applyCustom(
                    pitchSemitones, formant,
                    selectedVoicePreset.brightness, selectedVoicePreset.tremorDepth
                )
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        }
        pitchSlider.setOnSeekBarChangeListener(sliderListener)
        toneSlider.setOnSeekBarChangeListener(sliderListener)

        voiceSwitch.setOnCheckedChangeListener { _, checked ->
            if (!suppressSwitchEvents) setVoiceEnabled(checked)
        }
        swapSwitch.setOnCheckedChangeListener { _, checked ->
            if (!suppressSwitchEvents) setSwapEnabled(checked)
        }

        recordVoiceButton.setOnClickListener {
            if (voiceEngine.isRecordingClip) {
                val clip = voiceEngine.stopClipRecording()
                recordVoiceButton.text = getString(R.string.voice_record)
                if (clip != null) {
                    backgroundExecutor.execute {
                        val saved = saveVoiceClip(clip)
                        runOnUiThread {
                            Toast.makeText(
                                this,
                                if (saved) R.string.voice_clip_saved
                                else R.string.voice_clip_failed,
                                Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                } else {
                    Toast.makeText(this, R.string.voice_clip_failed, Toast.LENGTH_LONG).show()
                }
            } else if (voiceEngine.startClipRecording()) {
                recordVoiceButton.text = getString(R.string.voice_record_stop)
            } else {
                Toast.makeText(this, R.string.voice_start_failed, Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun selectVoicePreset(preset: VoicePreset) {
        selectedVoicePreset = preset
        voiceCustomActive = false
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
            .putString(PREF_VOICE_PRESET, preset.name).apply()
        refreshVoicePresetChips()
        // Reflect the preset on the fine-tune sliders.
        pitchSlider.progress = ((preset.pitchSemitones + 8.0) * 10).toInt().coerceIn(0, 160)
        toneSlider.progress = ((preset.formantRatio - 0.80) / 0.45 * 100).toInt().coerceIn(0, 100)
        voiceEngine.applyPreset(preset)
    }

    private fun refreshVoicePresetChips() {
        for ((index, chip) in voicePresetButtons.withIndex()) {
            val selected = VoicePreset.ALL[index] == selectedVoicePreset
            chip.setBackgroundResource(
                if (selected) R.drawable.bg_chip_selected else R.drawable.bg_chip
            )
            chip.setTextColor(
                ContextCompat.getColor(
                    this, if (selected) R.color.on_accent else R.color.on_surface
                )
            )
        }
    }

    private fun startVoiceChanger() {
        // Honour custom slider settings dragged while voice was off:
        // unconditionally applying the preset here made sliders show
        // custom values while the sound was the preset.
        if (voiceCustomActive) {
            voiceEngine.applyCustom(
                pitchSlider.progress / 10.0 - 8.0,
                0.80 + toneSlider.progress / 100.0 * 0.45,
                selectedVoicePreset.brightness, selectedVoicePreset.tremorDepth
            )
        } else {
            voiceEngine.applyPreset(selectedVoicePreset)
        }
        if (voiceEngine.start()) {
            voiceEnabled = true
            suppressSwitchEvents = true
            voiceSwitch.isChecked = true
            suppressSwitchEvents = false
            Toast.makeText(this, R.string.voice_on, Toast.LENGTH_SHORT).show()
        } else {
            voiceEnabled = false
            suppressSwitchEvents = true
            voiceSwitch.isChecked = false
            suppressSwitchEvents = false
            Toast.makeText(this, R.string.voice_start_failed, Toast.LENGTH_LONG).show()
        }
    }

    /** Voice changer on/off, driven by the settings switch. */
    private fun setVoiceEnabled(enabled: Boolean) {
        if (enabled) {
            if (ContextCompat.checkSelfPermission(
                    this, Manifest.permission.RECORD_AUDIO
                ) == PackageManager.PERMISSION_GRANTED
            ) {
                startVoiceChanger()
            } else {
                // Microphone permission is asked only now, when she first
                // switches the voice changer on — never at app launch.
                suppressSwitchEvents = true
                voiceSwitch.isChecked = false
                suppressSwitchEvents = false
                requestMicPermission.launch(Manifest.permission.RECORD_AUDIO)
            }
        } else {
            voiceEnabled = false
            if (videoRecorder.isBusy) {
                // Keep the engine feeding the recording, in her natural voice.
                voiceEngine.applyPreset(VoicePreset.ALL[0])
            } else {
                voiceEngine.stop()
                recordVoiceButton.text = getString(R.string.voice_record)
            }
            Toast.makeText(this, R.string.voice_off, Toast.LENGTH_SHORT).show()
        }
    }

    /** Swap on/off, kept in sync between the top icon and settings. */
    private fun setSwapEnabled(enabled: Boolean) {
        swapEngine.swapEnabled = enabled
        swapToggleButton.setBackgroundResource(
            if (enabled) R.drawable.bg_circle_button_active
            else R.drawable.bg_circle_button
        )
        swapToggleButton.alpha = if (enabled) 1f else 0.55f
        swapToggleButton.contentDescription = getString(
            if (enabled) R.string.action_swap_off else R.string.action_swap_on
        )
        suppressSwitchEvents = true
        swapSwitch.isChecked = enabled
        suppressSwitchEvents = false
    }

    // --- Camera chrome (top icons, shutter, modes, settings sheet) ----------

    private fun setupCameraChrome() {
        findViewById<ImageButton>(R.id.settingsButton).setOnClickListener {
            showSettings(true)
        }
        findViewById<View>(R.id.settingsScrim).setOnClickListener { showSettings(false) }
        onBackPressedDispatcher.addCallback(this,
            object : androidx.activity.OnBackPressedCallback(true) {
                override fun handleOnBackPressed() {
                    if (settingsOverlay.visibility == View.VISIBLE) {
                        showSettings(false)
                    } else {
                        isEnabled = false
                        onBackPressedDispatcher.onBackPressed()
                    }
                }
            })
        modePhoto.setOnClickListener { setVideoMode(false) }
        modeVideo.setOnClickListener { setVideoMode(true) }
        setVideoMode(true)
        // Round-crop the uploaded-face thumbnail inside its ring.
        faceThumbnail.clipToOutline = true
        faceThumbnail.outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                outline.setOval(0, 0, view.width, view.height)
            }
        }
        startFacePulse()
    }

    private fun showSettings(show: Boolean) {
        if (show) {
            settingsOverlay.visibility = View.VISIBLE
            settingsSheet.post {
                settingsSheet.translationY = settingsSheet.height.toFloat()
                settingsSheet.animate().translationY(0f).setDuration(260L).start()
            }
        } else {
            settingsSheet.animate()
                .translationY(settingsSheet.height.toFloat())
                .setDuration(220L)
                .withEndAction { settingsOverlay.visibility = View.GONE }
                .start()
        }
    }

    private fun setVideoMode(video: Boolean) {
        if (videoRecorder.isBusy) return
        videoMode = video
        modeVideo.setTextColor(
            ContextCompat.getColor(
                this, if (video) R.color.on_surface else R.color.on_surface_muted
            )
        )
        modePhoto.setTextColor(
            ContextCompat.getColor(
                this, if (video) R.color.on_surface_muted else R.color.on_surface
            )
        )
        modeVideo.typeface = if (video) {
            android.graphics.Typeface.DEFAULT_BOLD
        } else {
            android.graphics.Typeface.DEFAULT
        }
        modePhoto.typeface = if (video) {
            android.graphics.Typeface.DEFAULT
        } else {
            android.graphics.Typeface.DEFAULT_BOLD
        }
        shutterInner.setBackgroundResource(
            if (video) R.drawable.bg_shutter_video else R.drawable.bg_shutter_photo
        )
        shutterButton.contentDescription = getString(
            if (video) R.string.action_record_video else R.string.action_capture
        )
    }

    private fun onShutterTapped() {
        // A little press feedback, like a real shutter.
        shutterButton.animate().scaleX(0.92f).scaleY(0.92f).setDuration(70L)
            .withEndAction {
                shutterButton.animate().scaleX(1f).scaleY(1f).setDuration(120L).start()
            }.start()
        shutterButton.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        if (videoMode || videoRecorder.isRecording) toggleVideoRecording()
        else captureStill()
    }

    /**
     * Gentle pulse on the face button until a photo is added. Finite
     * (a few pulses, then rest) — an endless animation would waste battery
     * and keep the frame clock busy for no benefit; the hint pill remains.
     */
    private fun startFacePulse(remaining: Int = 6) {
        val pulse = findViewById<View>(R.id.facePulse)
        if (sourceBitmap != null || remaining <= 0) {
            pulse.visibility = View.GONE
            return
        }
        pulse.visibility = View.VISIBLE
        pulse.scaleX = 1f
        pulse.scaleY = 1f
        pulse.alpha = 0.7f
        pulse.animate().scaleX(1.22f).scaleY(1.22f).alpha(0f).setDuration(1100L)
            .withEndAction { startFacePulse(remaining - 1) }.start()
    }

    /** A photo was recognised: face button becomes its round thumbnail. */
    private fun onSourceFaceLoaded(bitmap: Bitmap, landmarks: FloatArray? = null) {
        // Crop around the recognised face when known (a centre crop can
        // miss an off-centre face entirely); centre otherwise.
        val side = minOf(bitmap.width, bitmap.height)
        var cropLeft = (bitmap.width - side) / 2
        var cropTop = (bitmap.height - side) / 2
        if (landmarks != null && landmarks.size >= 4) {
            var minX = 1f; var minY = 1f; var maxX = 0f; var maxY = 0f
            var i = 0
            while (i < landmarks.size / 2) {
                minX = minOf(minX, landmarks[i * 2]); maxX = maxOf(maxX, landmarks[i * 2])
                minY = minOf(minY, landmarks[i * 2 + 1]); maxY = maxOf(maxY, landmarks[i * 2 + 1])
                i += 4
            }
            val faceSide = maxOf(maxX - minX, maxY - minY) * 1.6f
            val cropSide = minOf(
                side,
                maxOf(1, (faceSide * maxOf(bitmap.width, bitmap.height)).toInt())
            )
            val cx = (minX + maxX) / 2f * bitmap.width
            val cy = (minY + maxY) / 2f * bitmap.height
            cropLeft = (cx - cropSide / 2f).toInt().coerceIn(0, bitmap.width - cropSide)
            cropTop = (cy - cropSide / 2f).toInt().coerceIn(0, bitmap.height - cropSide)
            val thumb = Bitmap.createBitmap(bitmap, cropLeft, cropTop, cropSide, cropSide)
            finishThumbnail(thumb, bitmap)
            return
        }
        val thumb = Bitmap.createBitmap(bitmap, cropLeft, cropTop, side, side)
        finishThumbnail(thumb, bitmap)
    }

    private fun finishThumbnail(thumb: Bitmap, source: Bitmap) {
        val scaled = Bitmap.createScaledBitmap(thumb, 180, 180, true)
        if (thumb !== source && thumb !== scaled) thumb.recycle()
        // Circular-mask the bitmap itself so the round thumbnail is round
        // on every device/render path, not just where outline clipping runs.
        val round = Bitmap.createBitmap(180, 180, Bitmap.Config.ARGB_8888)
        val roundCanvas = Canvas(round)
        val circlePaint = android.graphics.Paint(
            android.graphics.Paint.ANTI_ALIAS_FLAG
        )
        roundCanvas.drawCircle(90f, 90f, 90f, circlePaint)
        circlePaint.xfermode = android.graphics.PorterDuffXfermode(
            android.graphics.PorterDuff.Mode.SRC_IN
        )
        roundCanvas.drawBitmap(scaled, 0f, 0f, circlePaint)
        scaled.recycle()
        faceThumbnail.setImageBitmap(round)
        faceThumbnail.visibility = View.VISIBLE
        faceThumbnail.setBackgroundResource(R.drawable.bg_face_ring_active)
        faceIcon.visibility = View.GONE
        faceButton.contentDescription = getString(R.string.action_change_photo)
        faceHint.animate().alpha(0f).setDuration(300L)
            .withEndAction { faceHint.visibility = View.GONE }.start()
        findViewById<View>(R.id.facePulse).visibility = View.GONE
    }

    /** Dim the chrome while recording so the scene stays the hero. */
    private fun setRecordingChrome(recording: Boolean) {
        val alpha = if (recording) 0.35f else 1f
        for (view in listOf<View>(
            faceButton, modePhoto, modeVideo
        )) {
            view.animate().alpha(alpha).setDuration(250L).start()
            view.isEnabled = !recording
        }
        // v1.5.1: swap toggle stays live during recording; its alpha
        // always reflects swap state (1f on / 0.55f off), including
        // when recording chrome is restored after stopping.
        swapToggleButton.isEnabled = true
        swapToggleButton.animate()
            .alpha(if (swapEngine.swapEnabled) 1f else 0.55f)
            .setDuration(250L).start()
        // v1.5.1: flip stays visible and enabled while RECORDING — the
        // recording continues across the rebind (see flipCamera). Only a
        // flip already in flight keeps it dimmed/disabled.
        flipButton.visibility = View.VISIBLE
        flipButton.animate()
            .alpha(if (cameraFlipGate.isInFlight) 0.55f else 1f)
            .setDuration(250L).start()
        flipButton.isEnabled = !cameraFlipGate.isInFlight
        findViewById<View>(R.id.settingsButton).animate()
            .alpha(alpha).setDuration(250L).start()
        findViewById<View>(R.id.settingsButton).isEnabled = !recording
        if (recording) {
            statusText.visibility = View.GONE
            shutterInner.setBackgroundResource(R.drawable.bg_shutter_recording)
            val size = (30 * resources.displayMetrics.density).toInt()
            shutterInner.layoutParams = shutterInner.layoutParams.apply {
                width = size
                height = size
            }
            shutterButton.contentDescription =
                getString(R.string.action_stop_recording)
        } else {
            val size = (64 * resources.displayMetrics.density).toInt()
            shutterInner.layoutParams = shutterInner.layoutParams.apply {
                width = size
                height = size
            }
            setVideoMode(videoMode)
        }
        shutterInner.requestLayout()
    }

    /**
     * Front/back switch, including mid-recording (v1.5.1). The recorder
     * is an independent thread fed by offerFrame and the voice audio tap,
     * neither of which the rebind touches: during the camera gap it
     * repeat-renders the last frame and audio keeps flowing, then frames
     * from the new camera resume (stale-generation frames/results are
     * dropped in the analyzer callbacks, the swapped-face source
     * persists, tracking resets and re-acquires, and zoom is re-clamped
     * to the new camera's range on bind). Blocked only while the encoder
     * is STARTING/STOPPING (see [canFlipCamera]) and debounced by
     * [cameraFlipGate]. If the new camera fails to bind, startCamera's
     * failure path reverts [lensFacing] and rebinds the previous camera
     * once, so she is never stranded on a dead camera mid-recording.
     */
    private fun flipCamera() {
        if (!canFlipCamera(videoRecorder.stateMachine.state)) {
            Toast.makeText(this, R.string.recording_flip_wait, Toast.LENGTH_SHORT).show()
            return
        }
        if (!cameraFlipGate.tryAcquire(SystemClock.uptimeMillis())) return
        flipRevertFacing = lensFacing
        flipRevertTorchOn = torchOn
        val sequence = ++flipSequence
        // Torch intent is preserved (see torchOn): unbind extinguishes
        // it, the bind success path re-enables it on a back camera with
        // a flash and hides the button on the front camera.
        cameraGeneration++
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
            CameraSelector.LENS_FACING_BACK
        } else {
            CameraSelector.LENS_FACING_FRONT
        }
        swapEngine.resetTracking()
        cameraFaceSeen = false
        torchButton.visibility =
            if (lensFacing == CameraSelector.LENS_FACING_BACK) View.VISIBLE else View.GONE
        updateTorchButton()
        flipButton.isEnabled = false
        flipButton.alpha = 0.55f
        torchButton.isEnabled = false
        // Safety: a bind that never settles must not disable flipping
        // for the rest of the session. flipRevertFacing is deliberately
        // kept, so a late bind failure can still revert (a newer flip
        // overwrites it and stale generations are dropped in startCamera).
        statusHandler.postDelayed({
            if (sequence == flipSequence && cameraFlipGate.isInFlight) {
                releaseFlipGate()
            }
        }, FLIP_GATE_TIMEOUT_MS)
        startCamera()
    }

    /** Re-enables flip/torch chrome after a flip bind settles. */
    private fun releaseFlipGate() {
        cameraFlipGate.release()
        if (::flipButton.isInitialized) {
            flipButton.isEnabled = true
            flipButton.animate().alpha(1f).setDuration(150L).start()
        }
        if (::torchButton.isInitialized) torchButton.isEnabled = true
    }

    private fun saveVoiceClip(clip: File): Boolean {
        val name = "LiveFaceSwap_voice_" +
            SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".wav"
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Audio.Media.DISPLAY_NAME, name)
                    put(MediaStore.Audio.Media.MIME_TYPE, "audio/wav")
                    put(
                        MediaStore.Audio.Media.RELATIVE_PATH,
                        Environment.DIRECTORY_MUSIC + "/LiveFaceSwap"
                    )
                }
                val uri = contentResolver.insert(
                    MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, values
                ) ?: return false
                contentResolver.openOutputStream(uri)?.use { out ->
                    clip.inputStream().use { it.copyTo(out) }
                } ?: return false
                true
            } else {
                val dir = getExternalFilesDir(Environment.DIRECTORY_MUSIC) ?: return false
                clip.copyTo(File(dir, name), overwrite = true)
                true
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Saving voice clip failed", t)
            false
        }
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

    private fun startCamera() {
        val bindGeneration = ++cameraGeneration
        val facingAtBind = lensFacing
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (bindGeneration != cameraGeneration) return@addListener
            try {
                val provider = providerFuture.get()
                // Preview and analysis share a 4:3 aspect ratio so landmark
                // coordinates map exactly onto the preview (FILL_CENTER).
                val aspectRatioSelector = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(
                        AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                    )
                    .build()
                // Highest practical preview resolution (4:3 headroom is
                // what keeps digital zoom sharp instead of upscaled).
                val preview = Preview.Builder()
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(
                                AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                            )
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    Size(1920, 1440),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                                )
                            )
                            .build()
                    )
                    .build()
                    .also { it.surfaceProvider = previewView.surfaceProvider }

                val analysis = ImageAnalysis.Builder()
                    // 960x720 analysis for landmark quality at zoom; the
                    // adaptive controller downscales automatically if the
                    // measured inference time exceeds the frame budget.
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(
                                AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                            )
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    Size(960, 720),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                                )
                            )
                            .build()
                    )
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                    .also {
                        val analyzer = CameraFrameAnalyzer(
                                isFrontCamera = {
                                    facingAtBind == CameraSelector.LENS_FACING_FRONT
                                },
                                onFrame = { bitmap ->
                                    if (bindGeneration != cameraGeneration) return@CameraFrameAnalyzer
                                    // Recorder copies the frame first (it is
                                    // the exact frame landmarks will describe),
                                    // then MediaPipe tracks it. No-op when not
                                    // recording, so preview speed is unaffected.
                                    videoRecorder.offerFrame(bitmap)
                                    landmarkerHelper.detectLive(bitmap, bindGeneration)
                                },
                                onCameraAverageColor = { color ->
                                    if (bindGeneration == cameraGeneration && swapEngine.hasSource) {
                                        swapEngine.updateCameraAverageColor(color)
                                    }
                                },
                                onCameraColourStats = { stats ->
                                    if (bindGeneration == cameraGeneration && swapEngine.hasSource) {
                                        swapEngine.updateLiveColourStats(stats)
                                    }
                                },
                                onDirectionalLight = { left, right, noise ->
                                    if (bindGeneration == cameraGeneration && swapEngine.hasSource) {
                                        swapEngine.updateDirectionalLight(left, right, noise)
                                    }
                                },
                                onDiscrepancyGrid = { grid, cols, rows, region ->
                                    if (bindGeneration == cameraGeneration && swapEngine.hasSource) {
                                        swapEngine.updateDiscrepancyGrid(grid, cols, rows, region)
                                    }
                                }
                            )
                        frameAnalyzer = analyzer
                        it.setAnalyzer(cameraExecutor, analyzer)
                    }

                val selector = CameraSelector.Builder()
                    .requireLensFacing(facingAtBind)
                    .build()

                // Unbind only the previous Preview+Analysis (v1.5.1,
                // Gemini item): a mid-recording flip must not disturb
                // anything else, and the recorder/muxer — fed by
                // offerFrame/audio tap, not a CameraX use case — stays
                // alive holding the last frame across this gap. (Today
                // these are the only bound use cases, so this matches
                // unbindAll() in effect while staying safe if another
                // use case is ever bound.) Unbinding an already-unbound
                // pair after a failed flip is a no-op before the revert
                // rebind.
                val previousUseCases = listOfNotNull(boundPreview, boundAnalysis)
                if (previousUseCases.isNotEmpty()) {
                    provider.unbind(*previousUseCases.toTypedArray())
                }
                // No ViewPort: preview and analysis share the 4:3 aspect
                // and the overlay maps landmarks with the same FILL_CENTER
                // maths as PreviewView. A ViewPort crop on top of the
                // analyzer cropRect double-crops on some devices and
                // compresses the mesh to half the face width (phone proof).
                camera = provider.bindToLifecycle(this, selector, preview, analysis)
                boundPreview = preview
                boundAnalysis = analysis
                cameraStarted = true
                // Real zoom range of THIS camera (front often caps lower
                // than back): clamp the desired ratio honestly, apply it,
                // and mirror the hardware-reported ratio in the pill.
                val zoomState = camera?.cameraInfo?.zoomState?.value
                zoomMinRatio = zoomState?.minZoomRatio ?: 1f
                zoomMaxRatio = zoomState?.maxZoomRatio ?: 1f
                applyZoom(
                    ZoomLogic.clampZoom(zoomRatio, zoomMinRatio, zoomMaxRatio),
                    animate = false
                )
                // Dedupe: each (re)bind replaces the previous observer
                // instead of stacking one per flip on the old camera.
                zoomStateObserver?.let { zoomStateLiveData?.removeObserver(it) }
                val observer = Observer<ZoomState> { state ->
                    if (state != null) {
                        zoomMinRatio = state.minZoomRatio
                        zoomMaxRatio = state.maxZoomRatio
                        // Keep the desired ratio in sync with hardware
                        // (e.g. clamped on flip) so pinch/double-tap
                        // start from the real ratio, not a stale one.
                        zoomRatio = state.zoomRatio
                        updateZoomUi(state.zoomRatio)
                    }
                }
                zoomStateObserver = observer
                zoomStateLiveData = camera?.cameraInfo?.zoomState
                zoomStateLiveData?.observe(this, observer)
                val hasFlash = camera?.cameraInfo?.hasFlashUnit() == true
                // Torch intent survives a flip to the front camera (button
                // hidden, torch physically off after unbind) so flipping
                // back restores the light; only a back camera with no
                // flash unit clears it for good.
                if (facingAtBind == CameraSelector.LENS_FACING_BACK && !hasFlash) {
                    torchOn = false
                }
                torchButton.visibility =
                    if (facingAtBind == CameraSelector.LENS_FACING_BACK && hasFlash) {
                        View.VISIBLE
                    } else {
                        View.GONE
                    }
                if (torchOn && facingAtBind == CameraSelector.LENS_FACING_BACK && hasFlash) {
                    val boundCamera = camera
                    val future = boundCamera?.cameraControl?.enableTorch(true)
                    future?.addListener({
                        try {
                            future.get()
                        } catch (t: Throwable) {
                            Log.w(TAG, "Torch restore after flip failed", t)
                            // Only clear if this camera is still the bound
                            // one; a newer flip owns the intent now.
                            if (camera === boundCamera && torchOn) {
                                torchOn = false
                                updateTorchButton()
                            }
                        }
                    }, ContextCompat.getMainExecutor(this))
                }
                updateTorchButton()
                // Flip (if any) landed: no revert needed, re-enable flip.
                flipRevertFacing = null
                releaseFlipGate()
            } catch (t: Throwable) {
                if (bindGeneration != cameraGeneration) return@addListener
                Log.e(TAG, "Camera start failed", t)
                val revertFacing = flipRevertFacing
                if (revertFacing != null && revertFacing != facingAtBind) {
                    // Flip bind failed (possibly mid-recording, where the
                    // recorder is holding the last frame): revert facing
                    // and rebind the previous camera once. Clearing
                    // flipRevertFacing first makes the revert one-shot —
                    // if it also fails, the path below reports honestly
                    // instead of looping. The flip gate stays held until
                    // the revert bind settles.
                    flipRevertFacing = null
                    lensFacing = revertFacing
                    torchOn = flipRevertTorchOn
                    swapEngine.resetTracking()
                    cameraFaceSeen = false
                    cameraGeneration++
                    Toast.makeText(
                        this, R.string.camera_flip_failed, Toast.LENGTH_SHORT
                    ).show()
                    startCamera()
                    return@addListener
                }
                flipRevertFacing = null
                releaseFlipGate()
                cameraStarted = false
                enableCameraButton.visibility = View.VISIBLE
                Toast.makeText(this, R.string.capture_failed, Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** Prepared photo data, computed OFF the UI thread (v1.5.0). */
    private class PreparedPhoto(
        val averageColor: Int,
        val colourStats: ColourStats?,
        val mouthColour: FloatArray?,
        val hair: Pair<Bitmap, FloatArray>?
    )

    /**
     * Handles the picked photo: decode, recognise, prepare, lock in.
     *
     * v1.5.0 CRASH FIX: photo input must NEVER close the app. Before,
     * lockInSource ran on the UI thread and built the hair layer there
     * (ML segmenter init/inference + pixel loops), and neither the
     * executor body nor the UI callback was guarded — any exception
     * (or a native GPU-delegate crash / ANR) closed the app on photo
     * input. Now every heavy stage runs on photoExecutor inside
     * safePhotoStage fallbacks, and the UI callback only applies
     * prepared data inside a final guard.
     */
    private fun onPhotoPicked(uri: Uri) {
        setStatus(R.string.status_recognising, sticky = true)
        val pickedAtMs = SystemClock.uptimeMillis()
        val generation = ++photoGeneration
        val anglePhoto = pendingAnglePhoto
        photoExecutor.execute {
            var bitmap: Bitmap? = null
            try {
                bitmap = safePhotoStage(null) { decodePhoto(uri) }
                val decodedMs = SystemClock.uptimeMillis() - pickedAtMs
                if (bitmap == null) {
                    runOnUiThread {
                        if (generation == photoGeneration) {
                            setStatus(R.string.status_photo_unreadable)
                        }
                    }
                    return@execute
                }
                val photo = bitmap
                safePhotoStage(Unit) {
                    if (!landmarkerHelper.isReady) landmarkerHelper.warmUp()
                }
                val result = safePhotoStage<PhotoDetectionResult>(
                    PhotoDetectionResult.ModelUnavailable
                ) { landmarkerHelper.detectInPhoto(photo) }
                Log.i(
                    TAG,
                    "Upload: decode ${decodedMs}ms, detection $result in " +
                        "${SystemClock.uptimeMillis() - pickedAtMs}ms total"
                )
                // Heavy preparation OFF the UI thread, each stage guarded.
                Log.i(TAG, "PhotoStage:prepare result=$result")
                val prepared: PreparedPhoto? = when (result) {
                    is PhotoDetectionResult.Found -> if (
                        result.landmarks.size < 468 * 2 ||
                        result.landmarks.any { it.isNaN() || it.isInfinite() }
                    ) {
                        // Empty/short/NaN landmarks: approximate fallback,
                        // never index into them (Gemini crash rank 4).
                        Log.w(TAG, "PhotoStage:landmarks invalid, fallback")
                        PreparedPhoto(Color.GRAY, null, null, null)
                    } else PreparedPhoto(
                        averageColor = safePhotoStage(Color.GRAY) {
                            averageFaceColor(photo, result.landmarks)
                        },
                        colourStats = safePhotoStage(null) {
                            faceColourStats(photo, result.landmarks)
                        },
                        mouthColour = safePhotoStage(null) {
                            sampleMouthColour(photo, result.landmarks)
                        },
                        hair = safePhotoStage(null) {
                            buildHairLayer(photo, result.landmarks)
                        }
                    )
                    else -> {
                        val rect = safePhotoStage(
                            floatArrayOf(0.25f, 0.2f, 0.5f, 0.6f)
                        ) { fallbackFaceRect(photo.width, photo.height) }
                        PreparedPhoto(
                            averageColor = safePhotoStage(Color.GRAY) {
                                averageRegionColor(photo, rect)
                            },
                            colourStats = null,
                            mouthColour = null,
                            hair = null
                        )
                    }
                }
                runOnUiThread {
                    try {
                        if (generation != photoGeneration) {
                            prepared?.hair?.first?.recycle()
                            photo.recycle()
                            return@runOnUiThread
                        }
                        pendingAnglePhoto = false
                        when (result) {
                            is PhotoDetectionResult.Found -> {
                                if (anglePhoto && swapEngine.hasSource) {
                                    val yaw = safePhotoStage(0f) {
                                        poseFromLandmarks(result.landmarks, null).yawDeg
                                    }
                                    swapEngine.addAngleSource(
                                        photo, result.landmarks,
                                        prepared!!.averageColor, yaw
                                    )
                                    retiredSourceBitmaps.add(photo)
                                    prepared.hair?.first?.recycle()
                                    setStatus(R.string.status_angle_photo_added)
                                } else if (result.landmarks.size < 468 * 2) {
                                    lockInSource(
                                        photo, null, prepared!!, approximate = true
                                    )
                                } else {
                                    lockInSource(
                                        photo, result.landmarks, prepared!!,
                                        approximate = false
                                    )
                                }
                            }
                            PhotoDetectionResult.NoFace -> lockInSource(
                                photo, null, prepared!!, approximate = true
                            )
                            PhotoDetectionResult.ModelUnavailable -> {
                                if (landmarkerHelper.isReady) {
                                    lockInSource(
                                        photo, null, prepared!!, approximate = true
                                    )
                                } else {
                                    photo.recycle()
                                    setStatus(
                                        R.string.status_model_failed, sticky = true
                                    )
                                }
                            }
                        }
                    } catch (t: Throwable) {
                        // Last-resort guard: a photo must never close the app.
                        Log.e(TAG, "Photo lock-in failed; app stays open", t)
                        safePhotoStage(Unit) {
                            setStatus(R.string.status_photo_unreadable)
                        }
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Photo processing failed; app stays open", t)
                runOnUiThread {
                    if (generation == photoGeneration) {
                        setStatus(R.string.status_photo_unreadable)
                    }
                }
            }
        }
    }

    /** UI thread only: applies prepared data, no heavy work here. */
    private fun lockInSource(
        bitmap: Bitmap,
        landmarks: FloatArray?,
        prepared: PreparedPhoto,
        approximate: Boolean
    ) {
        val previous = sourceBitmap
        sourceBitmap = bitmap
        if (landmarks != null) {
            swapEngine.setSource(bitmap, landmarks, prepared.averageColor)
            swapEngine.setSourceColourStats(prepared.colourStats)
            prepared.mouthColour?.let {
                swapEngine.setMouthInteriorColor(it[0], it[1], it[2])
            }
            swapEngine.setHairLayer(prepared.hair?.first, prepared.hair?.second)
            prepared.hair?.first?.let { retiredSourceBitmaps.add(it) }
        } else {
            swapEngine.setSourceFallback(bitmap, prepared.averageColor)
            swapEngine.setSourceColourStats(null)
            swapEngine.setHairLayer(null, null)
        }
        setSwapEnabled(true)
        faceLockedAnnounced = false
        safePhotoStage(Unit) { onSourceFaceLoaded(bitmap, landmarks) }
        if (previous != null && previous !== bitmap) retiredSourceBitmaps.add(previous)
        if (approximate) {
            setStatus(R.string.status_face_approx)
            faceLockedAnnounced = true
        } else {
            updateStatus()
        }
    }

    /** Source mouth-interior colour sampled between the inner lips. */
    private fun sampleMouthColour(bitmap: Bitmap, landmarks: FloatArray): FloatArray? {
        if (landmarks.size < 292 * 2) return null
        var r = 0.0; var g = 0.0; var b = 0.0; var count = 0
        for (index in intArrayOf(13, 14, 78, 308, 82, 312)) {
            val x = (landmarks[index * 2] * bitmap.width).toInt()
                .coerceIn(0, bitmap.width - 1)
            val y = (landmarks[index * 2 + 1] * bitmap.height).toInt()
                .coerceIn(0, bitmap.height - 1)
            val pixel = bitmap.getPixel(x, y)
            r += Color.red(pixel); g += Color.green(pixel); b += Color.blue(pixel)
            count++
        }
        if (count == 0) return null
        return floatArrayOf(
            (r / count).toFloat(), (g / count).toFloat(), (b / count).toFloat()
        )
    }

    /** Mean/std skin colour sampled around the photo's landmarks. */
    private fun faceColourStats(bitmap: Bitmap, landmarks: FloatArray): ColourStats? {
        var count = 0
        var sumR = 0.0; var sumG = 0.0; var sumB = 0.0
        var sqR = 0.0; var sqG = 0.0; var sqB = 0.0
        var i = 0
        while (i < landmarks.size / 2) {
            // Skin-only stats: lips/eyes/brows excluded (Lab transfer).
            if (!isSkinSampleLandmark(i)) { i++; continue }
            val x = (landmarks[i * 2] * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
            val y = (landmarks[i * 2 + 1] * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
            val pixel = bitmap.getPixel(x, y)
            val r = Color.red(pixel).toDouble()
            val g = Color.green(pixel).toDouble()
            val b = Color.blue(pixel).toDouble()
            sumR += r; sumG += g; sumB += b
            sqR += r * r; sqG += g * g; sqB += b * b
            count++
            i += 3
        }
        if (count < 8) return null
        fun meanStd(sum: Double, sq: Double): Pair<Float, Float> {
            val mean = sum / count
            val variance = maxOf(0.0, sq / count - mean * mean)
            return mean.toFloat() to kotlin.math.sqrt(variance).toFloat()
        }
        val (mr, sr) = meanStd(sumR, sqR)
        val (mg, sg) = meanStd(sumG, sqG)
        val (mb, sb) = meanStd(sumB, sqB)
        if (!listOf(mr, mg, mb, sr, sg, sb).all { it.isFinite() }) return null
        return ColourStats(mr, mg, mb, maxOf(sr, 1f), maxOf(sg, 1f), maxOf(sb, 1f))
    }

    /**
     * Hair layer: ML segmenter matte when the model asset is bundled
     * (quality-gated, hysteresis alpha), else the heuristic matte
     * (also quality-gated). Either gate failing = no hair layer,
     * own hair shows — never a black box. See HairSegmenter.
     */
    private fun buildHairLayer(
        bitmap: Bitmap,
        landmarks: FloatArray
    ): Pair<Bitmap, FloatArray>? {
        // Each matte path guarded: ML failure -> heuristic -> no layer.
        safePhotoStage<Pair<Bitmap, FloatArray>?>(null) {
            buildHairLayerMl(bitmap, landmarks)
        }?.let { return it }
        return safePhotoStage(null) {
            buildHairLayerHeuristic(bitmap, landmarks)
        }
    }

    private fun buildHairLayerMl(
        bitmap: Bitmap,
        landmarks: FloatArray
    ): Pair<Bitmap, FloatArray>? {
        if (landmarks.size < 455 * 2) return null
        val mask = HairSegmenter.segmentHair(this, bitmap) ?: return null
        var minX = 1f; var maxX = 0f; var minY = 1f; var maxY = 0f
        for (index in FaceMesh.FACE_OVAL) {
            minX = minOf(minX, landmarks[index * 2])
            maxX = maxOf(maxX, landmarks[index * 2])
            minY = minOf(minY, landmarks[index * 2 + 1])
            maxY = maxOf(maxY, landmarks[index * 2 + 1])
        }
        val faceW = maxX - minX
        val faceH = maxY - minY
        if (faceW <= 0.05f || faceH <= 0.05f) return null
        val foreheadY = landmarks[10 * 2 + 1]
        val centreX = (minX + maxX) / 2f
        val left = (minX - faceW * 0.34f).coerceIn(0f, 1f)
        val right = (maxX + faceW * 0.34f).coerceIn(0f, 1f)
        val top = (foreheadY - faceH * 0.72f).coerceIn(0f, 1f)
        val bottom = (foreheadY + faceH * 0.42f).coerceIn(0f, 1f)
        if (right - left < 0.1f || bottom - top < 0.1f) return null
        val srcW = ((right - left) * bitmap.width).toInt().coerceAtLeast(1)
        val srcH = ((bottom - top) * bitmap.height).toInt().coerceAtLeast(1)
        val outW = minOf(srcW, 512)
        val outH = maxOf(1, srcH * outW / srcW)
        val pixels = IntArray(outW * outH)
        var kept = 0
        var keptConfSum = 0.0
        var borderAlphaSum = 0.0; var borderCount = 0
        var eyeAlphaSum = 0.0; var eyeCount = 0
        for (oy in 0 until outH) {
            val normY = top + (oy.toFloat() / outH) * (bottom - top)
            for (ox in 0 until outW) {
                val normX = left + (ox.toFloat() / outW) * (right - left)
                val confidence = HairSegmenter.sample(mask, normX, normY)
                var alpha = hairSoftAlpha(confidence)
                val sideDistance = kotlin.math.abs(normX - centreX) / faceW
                val belowForehead = (normY - foreheadY) / faceH
                val interiorFade = when {
                    belowForehead <= 0.04f -> 1f
                    sideDistance > 0.46f ->
                        (1f - (belowForehead - 0.04f) / 0.38f).coerceIn(0f, 1f)
                    else -> (1f - (belowForehead - 0.04f) / 0.08f).coerceIn(0f, 1f)
                }
                alpha *= interiorFade
                val edgeX = minOf(ox, outW - 1 - ox).toFloat() / maxOf(1f, outW * 0.06f)
                val edgeY = minOf(oy, outH - 1 - oy).toFloat() / maxOf(1f, outH * 0.06f)
                alpha *= minOf(1f, edgeX, edgeY).coerceIn(0f, 1f)
                val a = (alpha * 255f).toInt().coerceIn(0, 255)
                if (alpha > 0.5f) { kept++; keptConfSum += confidence }
                val borderBand = maxOf(1, (outW * 0.04f).toInt())
                if (ox < borderBand || oy < borderBand ||
                    ox >= outW - borderBand || oy >= outH - borderBand
                ) { borderAlphaSum += alpha; borderCount++ }
                if (sideDistance <= 0.46f && belowForehead > 0.12f) {
                    eyeAlphaSum += alpha; eyeCount++
                }
                val sx = (normX * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
                val sy = (normY * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
                val pixel = bitmap.getPixel(sx, sy)
                pixels[oy * outW + ox] = Color.argb(
                    a,
                    Color.red(pixel) * a / 255,
                    Color.green(pixel) * a / 255,
                    Color.blue(pixel) * a / 255
                )
            }
        }
        val accepted = hairMlMatteAccepted(
            keptFraction = kept.toFloat() / maxOf(1, outW * outH),
            borderAlpha = if (borderCount > 0)
                (borderAlphaSum / borderCount).toFloat() else 1f,
            eyeBandAlpha = if (eyeCount > 0)
                (eyeAlphaSum / eyeCount).toFloat() else 0f,
            meanKeptConfidence = if (kept > 0)
                (keptConfSum / kept).toFloat() else 0f,
            sourceFaceWidthFrac = faceW
        )
        if (!accepted) return null
        val hair = Bitmap.createBitmap(pixels, outW, outH, Bitmap.Config.ARGB_8888)
        return hair to floatArrayOf(left, top, right - left, bottom - top, faceW)
    }

    /**
     * Builds a matted hair layer from the source photo. Heuristic matte:
     * region above/around the face oval, alpha from colour distance to the
     * background sampled at the region corners, feathered, face interior
     * excluded. Honest limit: this is not neural hair segmentation — busy
     * backgrounds similar to hair colour can leak; the feather + sway keep
     * it looking alive rather than a hard cut-out.
     * Returns (hairBitmap, anchorRectNormalised) or null.
     */
    private fun buildHairLayerHeuristic(
        bitmap: Bitmap,
        landmarks: FloatArray
    ): Pair<Bitmap, FloatArray>? {
        if (landmarks.size < 455 * 2) return null
        var minX = 1f; var maxX = 0f; var minY = 1f; var maxY = 0f
        for (index in FaceMesh.FACE_OVAL) {
            minX = minOf(minX, landmarks[index * 2])
            maxX = maxOf(maxX, landmarks[index * 2])
            minY = minOf(minY, landmarks[index * 2 + 1])
            maxY = maxOf(maxY, landmarks[index * 2 + 1])
        }
        val faceW = maxX - minX
        val faceH = maxY - minY
        if (faceW <= 0.05f || faceH <= 0.05f) return null
        val foreheadY = landmarks[10 * 2 + 1]
        val centreX = (minX + maxX) / 2f
        val left = (minX - faceW * 0.34f).coerceIn(0f, 1f)
        val right = (maxX + faceW * 0.34f).coerceIn(0f, 1f)
        val top = (foreheadY - faceH * 0.72f).coerceIn(0f, 1f)
        val bottom = (foreheadY + faceH * 0.42f).coerceIn(0f, 1f)
        if (right - left < 0.1f || bottom - top < 0.1f) return null
        val srcLeft = (left * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
        val srcTop = (top * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
        val srcW = ((right - left) * bitmap.width).toInt()
            .coerceIn(1, bitmap.width - srcLeft)
        val srcH = ((bottom - top) * bitmap.height).toInt()
            .coerceIn(1, bitmap.height - srcTop)
        // Background colour from the anchor region's top corners.
        fun cornerAvg(cx: Int, cy: Int): Triple<Float, Float, Float> {
            var r = 0f; var g = 0f; var b = 0f; var n = 0
            for (dy in 0 until 6) for (dx in 0 until 6) {
                val x = (cx + dx).coerceIn(0, bitmap.width - 1)
                val y = (cy + dy).coerceIn(0, bitmap.height - 1)
                val pixel = bitmap.getPixel(x, y)
                r += Color.red(pixel); g += Color.green(pixel); b += Color.blue(pixel); n++
            }
            return Triple(r / n, g / n, b / n)
        }
        val bg1 = cornerAvg(srcLeft, srcTop)
        val bg2 = cornerAvg(srcLeft + srcW - 6, srcTop)
        val bgR = (bg1.first + bg2.first) / 2f
        val bgG = (bg1.second + bg2.second) / 2f
        val bgB = (bg1.third + bg2.third) / 2f
        val outW = minOf(srcW, 512)
        val outH = maxOf(1, srcH * outW / srcW)
        val pixels = IntArray(outW * outH)
        var kept = 0
        var borderAlphaSum = 0.0; var borderCount = 0
        var eyeAlphaSum = 0.0; var eyeCount = 0
        var sepSum = 0.0; var sepCount = 0
        for (oy in 0 until outH) {
            val normY = top + (oy.toFloat() / outH) * (bottom - top)
            for (ox in 0 until outW) {
                val normX = left + (ox.toFloat() / outW) * (right - left)
                val sx = (normX * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
                val sy = (normY * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
                val pixel = bitmap.getPixel(sx, sy)
                val dr = Color.red(pixel) - bgR
                val dg = Color.green(pixel) - bgG
                val db = Color.blue(pixel) - bgB
                val dist = kotlin.math.sqrt(dr * dr + dg * dg + db * db)
                val ramp = ((dist - 38f) / 70f).coerceIn(0f, 1f)
                var alpha = ramp * ramp * (3f - 2f * ramp) * 0.92f
                // Exclude face interior: below the forehead line and inside
                // the oval width, fade out; side hair may fall lower.
                val sideDistance = kotlin.math.abs(normX - centreX) / faceW
                val belowForehead = (normY - foreheadY) / faceH
                val interiorFade = when {
                    belowForehead <= 0.04f -> 1f
                    sideDistance > 0.46f ->
                        (1f - (belowForehead - 0.04f) / 0.38f).coerceIn(0f, 1f)
                    else -> (1f - (belowForehead - 0.04f) / 0.08f).coerceIn(0f, 1f)
                }
                alpha *= interiorFade
                // Feather anchor edges.
                val edgeX = minOf(ox, outW - 1 - ox).toFloat() / maxOf(1f, outW * 0.06f)
                val edgeY = minOf(oy, outH - 1 - oy).toFloat() / maxOf(1f, outH * 0.06f)
                alpha *= minOf(1f, edgeX, edgeY).coerceIn(0f, 1f)
                val a = (alpha * 255f).toInt().coerceIn(0, 255)
                if (alpha > 0.5f) kept++
                val borderBand = maxOf(1, (outW * 0.04f).toInt())
                if (ox < borderBand || oy < borderBand ||
                    ox >= outW - borderBand || oy >= outH - borderBand
                ) { borderAlphaSum += alpha; borderCount++ }
                if (sideDistance <= 0.46f && belowForehead > 0.12f) {
                    eyeAlphaSum += alpha; eyeCount++
                }
                if (belowForehead in -0.45f..-0.05f && sideDistance <= 0.35f) {
                    sepSum += dist; sepCount++
                }
                // Premultiplied pixels (straight RGB at alpha<255
                // renders as a bright fringe / black-box edge).
                pixels[oy * outW + ox] = Color.argb(
                    a,
                    Color.red(pixel) * a / 255,
                    Color.green(pixel) * a / 255,
                    Color.blue(pixel) * a / 255
                )
            }
        }
        // Quality gate: hair layer OFF unless provably good. A missing
        // layer (own hair shows) always beats a black/textured rectangle
        // (v1.4.4 phone proof). Dark bg + dark hair gates OFF honestly.
        val cornerDist = kotlin.math.sqrt(
            (bg1.first - bg2.first) * (bg1.first - bg2.first) +
                (bg1.second - bg2.second) * (bg1.second - bg2.second) +
                (bg1.third - bg2.third) * (bg1.third - bg2.third)
        )
        val stats = HairMatteStats(
            cornerDistance = cornerDist,
            separability = if (sepCount > 0) (sepSum / sepCount).toFloat() else 0f,
            keptFraction = kept.toFloat() / maxOf(1, outW * outH),
            borderAlpha = if (borderCount > 0)
                (borderAlphaSum / borderCount).toFloat() else 1f,
            eyeBandAlpha = if (eyeCount > 0)
                (eyeAlphaSum / eyeCount).toFloat() else 0f,
            anchorClamped = left <= 0.005f || right >= 0.995f || top <= 0.005f,
            sourceFaceWidthFrac = faceW
        )
        if (!hairMatteAccepted(stats)) return null
        val hair = Bitmap.createBitmap(pixels, outW, outH, Bitmap.Config.ARGB_8888)
        return hair to floatArrayOf(left, top, right - left, bottom - top, faceW)
    }

    /** Average colour inside a normalised rectangle of the photo. */
    private fun averageRegionColor(bitmap: Bitmap, rect: FloatArray): Int {
        var r = 0L; var g = 0L; var b = 0L; var count = 0
        val startX = (rect[0] * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
        val endX = ((rect[0] + rect[2]) * bitmap.width).toInt().coerceIn(startX + 1, bitmap.width)
        val startY = (rect[1] * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
        val endY = ((rect[1] + rect[3]) * bitmap.height).toInt().coerceIn(startY + 1, bitmap.height)
        var y = startY
        while (y < endY) {
            var x = startX
            while (x < endX) {
                val pixel = bitmap.getPixel(x, y)
                r += Color.red(pixel); g += Color.green(pixel); b += Color.blue(pixel)
                count++
                x += maxOf(1, (endX - startX) / 24)
            }
            y += maxOf(1, (endY - startY) / 24)
        }
        if (count == 0) return Color.TRANSPARENT
        return Color.rgb((r / count).toInt(), (g / count).toInt(), (b / count).toInt())
    }

    /**
     * Decodes the picked photo downscaled to at most [MAX_PHOTO_DIMENSION]px
     * (plenty for a face texture, much faster and lighter on memory).
     *
     * v1.5.1: accept ANY decodable image (JPEG/PNG/WebP/HEIC/HEIF/
     * AVIF/BMP/GIF first frame, and anything else the phone can
     * decode). MIME type and file extension are NEVER trusted or
     * gated on — providers report null/octet-stream/wrong types for
     * good photos. The old single-strategy decode rejected every
     * photo whose BitmapFactory bounds came back unreadable (HEIC/
     * AVIF on many phones, cloud-backed picker items) and re-opened
     * the picker stream three times, which some providers refuse.
     *
     * Ladder, each stage guarded so one failure falls through:
     *  1. Read the bytes ONCE (bounded by [MAX_PHOTO_BYTES]; over-cap
     *     skips byte strategies, it is not a rejection).
     *  2. BitmapFactory from bytes: bounds + sampled decode.
     *  3. ImageDecoder (API 28+; minSdk is 26): target size during
     *     decode (smaller on low-RAM devices), software allocator,
     *     sRGB target colour space; handles HEIF/AVIF where the
     *     device codec exists and bakes in EXIF orientation itself.
     *  4. ContentResolver.loadThumbnail (API 29+): the provider
     *     generates the image, so it can succeed even when this
     *     process has no codec for the format; already oriented.
     *  5. BitmapFactory stream decode (bounds + sampled), for
     *     over-cap files and providers that only stream.
     * EXIF orientation is applied manually only to BitmapFactory
     * results (from the bytes when held), never on top of
     * ImageDecoder/loadThumbnail results, which are pre-oriented.
     */
    private fun decodePhoto(uri: Uri): Bitmap? {
        val bytes = safePhotoStage<ByteArray?>(null) {
            readPhotoBytesBounded(uri)
        }
        if (bytes != null) {
            val mime = safePhotoStage<String?>(null) {
                contentResolver.getType(uri)
            }
            val decision = photoDecodeDecision(bytes, mimeType = mime)
            Log.i(
                TAG,
                "Photo decode: format=${decision.format} " +
                    "bytes=${bytes.size} mime=$mime"
            )
            if (!decision.attemptDecode) return null
        } else {
            Log.i(TAG, "Photo decode: no bytes held, URI strategies only")
        }
        val orientation = safePhotoStage(ExifInterface.ORIENTATION_NORMAL) {
            photoExifOrientation(bytes, uri)
        }
        // Low-RAM devices decode to a smaller target from the start
        // (1024px / 1MP instead of 1600px / 2.56MP).
        val isLowRam = safePhotoStage(false) {
            (getSystemService(ACTIVITY_SERVICE)
                as? android.app.ActivityManager)?.isLowRamDevice == true
        }
        val maxDimension = photoMaxDimensionPx(isLowRam)
        val maxPixels = photoMaxPixels(isLowRam)
        if (isLowRam) Log.i(TAG, "Photo decode: low-RAM target $maxDimension")
        // A normalize failure must fall through to the next strategy,
        // not fail the whole photo.
        fun finish(decoded: Bitmap?, orient: Int): Bitmap? =
            decoded?.let {
                safePhotoStage<Bitmap?>(null) {
                    normalizePhotoBitmap(it, orient, maxDimension)
                }
            }
        // 2. BitmapFactory from the bytes already in hand.
        if (bytes != null) {
            finish(
                safePhotoStage<Bitmap?>(null) {
                    decodePhotoWithBitmapFactory(bytes, maxDimension, maxPixels)
                },
                orientation
            )?.let { return it }
        }
        // 3. ImageDecoder (API 28+), pre-oriented: no manual EXIF.
        finish(
            safePhotoStage<Bitmap?>(null) {
                decodePhotoWithImageDecoder(bytes, uri, maxDimension, maxPixels)
            },
            ExifInterface.ORIENTATION_NORMAL
        )?.let { return it }
        // 4. Provider thumbnail (API 29+), pre-oriented.
        finish(
            safePhotoStage<Bitmap?>(null) {
                decodePhotoWithThumbnail(uri, maxDimension)
            },
            ExifInterface.ORIENTATION_NORMAL
        )?.let { return it }
        // 5. Stream decode fallback (over-cap / stream-only items).
        finish(
            safePhotoStage<Bitmap?>(null) {
                decodePhotoWithStream(uri, maxDimension, maxPixels)
            },
            orientation
        )?.let { return it }
        Log.e(TAG, "Photo decode: every strategy failed")
        return null
    }

    /**
     * Reads the picked item once, up to [MAX_PHOTO_BYTES]. Returns
     * null when the stream cannot be opened or the file is over the
     * cap (URI-based strategies still run); an empty file returns an
     * empty array so it is rejected without further work.
     */
    private fun readPhotoBytesBounded(uri: Uri): ByteArray? {
        val stream = contentResolver.openInputStream(uri) ?: return null
        stream.use { input ->
            val out = java.io.ByteArrayOutputStream(256 * 1024)
            val buffer = ByteArray(64 * 1024)
            var total = 0L
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                total += read
                if (!photoBytesWithinCap(total)) {
                    Log.i(TAG, "Photo decode: over byte cap, streaming")
                    return null
                }
                out.write(buffer, 0, read)
            }
            return out.toByteArray()
        }
    }

    /** Bounds + sampled BitmapFactory decode from bytes in hand. */
    private fun decodePhotoWithBitmapFactory(
        bytes: ByteArray,
        maxDimension: Int,
        maxPixels: Long
    ): Bitmap? {
        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        val plan = photoDecodePlan(
            bounds.outWidth, bounds.outHeight, maxDimension, maxPixels
        )
            ?: return null
        var sample = plan.sampleSize
        repeat(3) {
            val options = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inPreferredColorSpace = android.graphics.ColorSpace.get(
                    android.graphics.ColorSpace.Named.SRGB
                )
            }
            val bitmap = BitmapFactory.decodeByteArray(
                bytes, 0, bytes.size, options
            )
            if (bitmap != null && bitmap.width > 0 && bitmap.height > 0) {
                return bitmap
            }
            bitmap?.recycle()
            sample *= 2
        }
        return null
    }

    /**
     * ImageDecoder decode (API 28+; minSdk 26 so guarded). Target
     * size is set from the header so a huge photo is scaled during
     * decode, and the software allocator keeps pixels readable by
     * the face pipeline (no hardware bitmaps). Animated images
     * decode to their first frame.
     */
    private fun decodePhotoWithImageDecoder(
        bytes: ByteArray?,
        uri: Uri,
        maxDimension: Int,
        maxPixels: Long
    ): Bitmap? {
        if (Build.VERSION.SDK_INT < 28) return null
        val source = if (bytes != null) {
            // ByteBuffer overload is API 28; the ByteArray overload
            // is API 31 and would fail on Android 9-11.
            android.graphics.ImageDecoder.createSource(
                java.nio.ByteBuffer.wrap(bytes)
            )
        } else {
            android.graphics.ImageDecoder.createSource(
                contentResolver, uri
            )
        }
        val bitmap = android.graphics.ImageDecoder.decodeBitmap(source) {
                decoder, info, _ ->
            decoder.allocator =
                android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.isMutableRequired = true
            // Face pipeline works in sRGB; convert wide-gamut
            // (Display-P3 etc.) sources during decode.
            decoder.setTargetColorSpace(
                android.graphics.ColorSpace.get(
                    android.graphics.ColorSpace.Named.SRGB
                )
            )
            val target = photoTargetSize(
                info.size.width, info.size.height,
                maxDimension, maxPixels
            )
            if (target != null &&
                (target.first != info.size.width ||
                    target.second != info.size.height)
            ) {
                decoder.setTargetSize(target.first, target.second)
            }
        }
        if (bitmap.width <= 0 || bitmap.height <= 0) {
            bitmap.recycle()
            return null
        }
        return bitmap
    }

    /**
     * Provider-generated thumbnail (API 29+). The provider (photo
     * picker / MediaStore / cloud app) decodes or transcodes, so
     * this succeeds for formats this process cannot decode itself.
     */
    private fun decodePhotoWithThumbnail(
        uri: Uri,
        maxDimension: Int
    ): Bitmap? {
        if (Build.VERSION.SDK_INT < 29) return null
        val bitmap = contentResolver.loadThumbnail(
            uri,
            Size(maxDimension, maxDimension),
            null
        )
        if (bitmap.width <= 0 || bitmap.height <= 0) {
            bitmap.recycle()
            return null
        }
        return bitmap
    }

    /** Bounds + sampled stream decode; last resort, opens twice. */
    private fun decodePhotoWithStream(
        uri: Uri,
        maxDimension: Int,
        maxPixels: Long
    ): Bitmap? {
        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, bounds)
        } ?: return null
        val plan = photoDecodePlan(
            bounds.outWidth, bounds.outHeight, maxDimension, maxPixels
        )
            ?: return null
        var sample = plan.sampleSize
        repeat(3) {
            val options = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inPreferredColorSpace = android.graphics.ColorSpace.get(
                    android.graphics.ColorSpace.Named.SRGB
                )
            }
            val bitmap = contentResolver.openInputStream(uri)?.use {
                    stream ->
                BitmapFactory.decodeStream(stream, null, options)
            }
            if (bitmap != null && bitmap.width > 0 && bitmap.height > 0) {
                return bitmap
            }
            bitmap?.recycle()
            sample *= 2
        }
        return null
    }

    /** EXIF orientation from the bytes in hand, else from a stream. */
    private fun photoExifOrientation(bytes: ByteArray?, uri: Uri): Int {
        val fromBytes = if (bytes != null) {
            ExifInterface(java.io.ByteArrayInputStream(bytes))
                .getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
        } else {
            null
        }
        if (fromBytes != null) return fromBytes
        return contentResolver.openInputStream(uri)?.use { stream ->
            ExifInterface(stream).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL
    }

    /**
     * Applies EXIF [orientation] (BitmapFactory results only),
     * downscales to the cap, and flattens alpha/config to opaque
     * ARGB_8888 on white. Returns null only if the bitmap is empty.
     */
    private fun normalizePhotoBitmap(
        decoded: Bitmap,
        orientation: Int,
        maxDimension: Int
    ): Bitmap? {
        var bitmap = decoded
        if (bitmap.width <= 0 || bitmap.height <= 0) {
            bitmap.recycle()
            return null
        }
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL ->
                matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL ->
                matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f); matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f); matrix.postScale(-1f, 1f)
            }
        }
        if (!matrix.isIdentity) {
            val transformed = Bitmap.createBitmap(
                bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
            )
            if (transformed !== bitmap) bitmap.recycle()
            bitmap = transformed
        }
        val longest = maxOf(bitmap.width, bitmap.height)
        if (longest > maxDimension) {
            val scale = maxDimension.toFloat() / longest
            val scaled = Bitmap.createScaledBitmap(
                bitmap,
                maxOf(1, (bitmap.width * scale).toInt()),
                maxOf(1, (bitmap.height * scale).toInt()),
                true
            )
            if (scaled !== bitmap) bitmap.recycle()
            bitmap = scaled
        }
        if (bitmap.config != Bitmap.Config.ARGB_8888 || bitmap.hasAlpha()) {
            val copy = Bitmap.createBitmap(
                bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888
            )
            val canvas = Canvas(copy)
            canvas.drawColor(Color.WHITE)
            canvas.drawBitmap(bitmap, 0f, 0f, null)
            bitmap.recycle()
            bitmap = copy
        }
        return bitmap
    }

    /** Average colour sampled at the photo's landmark points. */
    private fun averageFaceColor(bitmap: Bitmap, landmarks: FloatArray): Int {
        var r = 0L
        var g = 0L
        var b = 0L
        var count = 0
        var i = 0
        while (i < landmarks.size / 2) {
            val x = (landmarks[i * 2] * bitmap.width).toInt()
                .coerceIn(0, bitmap.width - 1)
            val y = (landmarks[i * 2 + 1] * bitmap.height).toInt()
                .coerceIn(0, bitmap.height - 1)
            val pixel = bitmap.getPixel(x, y)
            r += Color.red(pixel)
            g += Color.green(pixel)
            b += Color.blue(pixel)
            count++
            i += 4
        }
        if (count == 0) return Color.TRANSPARENT
        return Color.rgb((r / count).toInt(), (g / count).toInt(), (b / count).toInt())
    }

    /** Composites preview + swapped face and saves it to the gallery. */
    // --- Zoom ------------------------------------------------------------

    private fun setupZoomControls() {
        zoomSlider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (!fromUser || suppressZoomSlider) return
                applyZoom(
                    ZoomLogic.sliderToZoom(
                        progress / 1000f, zoomMinRatio, zoomMaxRatio
                    ),
                    animate = false
                )
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {
                zoomAnimator?.cancel()
            }
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
        zoomLabel.setOnClickListener {
            applyZoom(
                ZoomLogic.doubleTapTarget(zoomRatio, zoomMinRatio, zoomMaxRatio),
                animate = true
            )
        }
        updateZoomUi(zoomRatio)
    }

    /** Applies [target] (clamped to the real range), smoothly if asked. */
    private fun applyZoom(target: Float, animate: Boolean) {
        val clamped = ZoomLogic.clampZoom(target, zoomMinRatio, zoomMaxRatio)
        zoomAnimator?.cancel()
        if (!animate || clamped == zoomRatio) {
            zoomRatio = clamped
            camera?.cameraControl?.setZoomRatio(clamped)
            updateZoomUi(clamped)
            return
        }
        val start = zoomRatio
        zoomAnimator = ValueAnimator.ofFloat(start, clamped).apply {
            duration = 220L
            addUpdateListener { animation ->
                val ratio = animation.animatedValue as Float
                zoomRatio = ratio
                camera?.cameraControl?.setZoomRatio(ratio)
                updateZoomUi(ratio)
            }
            start()
        }
    }

    private fun updateZoomUi(ratio: Float) {
        zoomLabel.text = String.format(Locale.US, "%.1f×", ratio)
        suppressZoomSlider = true
        zoomSlider.progress =
            (ZoomLogic.zoomToSlider(ratio, zoomMinRatio, zoomMaxRatio) * 1000f).toInt()
        suppressZoomSlider = false
        zoomSlider.isEnabled = zoomMaxRatio > zoomMinRatio + 0.01f
    }

    private fun captureStill() {
        // Face capture works with or without a swap loaded — she may simply
        // want a photo of the moment.
        shutterFlash.alpha = 0.85f
        shutterFlash.animate().alpha(0f).setDuration(220L).start()
        shutterButton.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        val previewBitmap = previewView.bitmap
        if (previewBitmap == null || overlayView.width == 0 || overlayView.height == 0) {
            Toast.makeText(this, R.string.capture_failed, Toast.LENGTH_LONG).show()
            return
        }
        val output = Bitmap.createBitmap(
            previewBitmap.width, previewBitmap.height, Bitmap.Config.ARGB_8888
        )
        val canvas = Canvas(output)
        canvas.drawBitmap(previewBitmap, 0f, 0f, null)
        canvas.save()
        canvas.scale(
            previewBitmap.width.toFloat() / overlayView.width,
            previewBitmap.height.toFloat() / overlayView.height
        )
        overlayView.draw(canvas)
        canvas.restore()
        previewBitmap.recycle()

        val thumbScale = minOf(160f / output.width, 160f / output.height)
        val thumbnailBitmap = Bitmap.createScaledBitmap(
            output,
            maxOf(1, (output.width * thumbScale).toInt()),
            maxOf(1, (output.height * thumbScale).toInt()),
            true
        )
        backgroundExecutor.execute {
            val savedUri = saveToGallery(output)
            output.recycle()
            runOnUiThread {
                if (savedUri != null) {
                    lastCaptureUri = savedUri
                    lastCaptureIsVideo = false
                    lastCaptureThumbnail.setImageBitmap(thumbnailBitmap)
                    lastCaptureThumbnail.visibility = View.VISIBLE
                }
                Toast.makeText(
                    this,
                    if (savedUri != null) R.string.capture_saved else R.string.capture_failed,
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    private fun saveToGallery(bitmap: Bitmap): Uri? {
        val name = "LiveFaceSwap_" +
            SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".jpg"
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(
                        MediaStore.Images.Media.RELATIVE_PATH,
                        Environment.DIRECTORY_PICTURES + "/LiveFaceSwap"
                    )
                }
                val uri = contentResolver.insert(
                    MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values
                ) ?: return null
                contentResolver.openOutputStream(uri)?.use { out ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
                } ?: return null
                uri
            } else {
                // Android 8/9: save into the app's own pictures folder.
                val dir = getExternalFilesDir(Environment.DIRECTORY_PICTURES)
                    ?: return null
                val file = File(dir, name)
                FileOutputStream(file).use { out ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
                }
                FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Saving capture failed", t)
            null
        }
    }

    private fun updateStatus() {
        when {
            !modelReady -> setStatus(R.string.status_loading_model, sticky = true)
            // No photo yet: the hint by the face button guides her; no banner.
            !swapEngine.hasSource -> hideStatus()
            cameraFaceSeen -> {
                // Announce the lock once, then get out of the way — dropping
                // the phone and coming back must not flash messages.
                if (!faceLockedAnnounced) {
                    faceLockedAnnounced = true
                    setStatus(R.string.status_face_locked)
                }
            }
            else -> Unit // face out of frame: blend silently, no nagging pill
        }
    }

    private fun setStatus(resId: Int, sticky: Boolean = false) {
        lastStatusRes = resId
        statusHandler.removeCallbacks(hideStatusRunnable)
        statusText.animate().cancel()
        statusText.text = getString(resId)
        statusText.visibility = View.VISIBLE
        statusText.alpha = 1f
        if (!sticky) statusHandler.postDelayed(hideStatusRunnable, 3200L)
    }

    private fun hideStatus() {
        statusHandler.removeCallbacks(hideStatusRunnable)
        statusText.visibility = View.GONE
    }

    // --- Video recording -------------------------------------------------------

    private fun toggleVideoRecording() {
        if (videoRecorder.isRecording) {
            shutterButton.isEnabled = false
            videoRecorder.stop()
            return
        }
        if (videoRecorder.isBusy) return
        if (!cameraStarted) {
            Toast.makeText(this, R.string.capture_failed, Toast.LENGTH_LONG).show()
            return
        }
        val availableBytes = try {
            StatFs(cacheDir.absolutePath).availableBytes
        } catch (_: Throwable) {
            Long.MAX_VALUE
        }
        if (availableBytes < MIN_FREE_BYTES_FOR_RECORDING) {
            Toast.makeText(this, R.string.recording_low_storage, Toast.LENGTH_LONG).show()
            return
        }
        if (ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
        ) {
            startVideoRecording(withAudio = true)
        } else {
            pendingVideoRecord = true
            requestMicPermission.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    private fun startVideoRecording(withAudio: Boolean) {
        voiceWasRunningBeforeRecording = voiceEngine.isRunning
        if (withAudio) {
            if (!voiceEngine.isRunning) {
                // Voice changer off: record her natural voice. On: the tap
                // below carries the changed voice exactly as she hears it.
                voiceEngine.applyPreset(VoicePreset.ALL[0])
                if (!voiceEngine.start()) {
                    Toast.makeText(this, R.string.recording_no_audio, Toast.LENGTH_LONG).show()
                    startVideoRecording(withAudio = false)
                    return
                }
            }
            // Mute the speaker monitor while recording to prevent feedback;
            // the changed voice still goes into the video.
            voiceEngine.monitorMuted = true
            voiceEngine.audioTap = { samples, count, samplesBefore ->
                videoRecorder.offerAudio(samples, count, samplesBefore)
            }
        }
        recordingErrorShown = false
        val previewAspect = if (previewView.width > 0 && previewView.height > 0) {
            previewView.width.toFloat() / previewView.height.toFloat()
        } else {
            0.75f
        }
        val started = videoRecorder.start(
            withAudio = withAudio,
            targetAspect = previewAspect,
            onStarted = {
                runOnUiThread {
                    shutterButton.isEnabled = true
                    setRecordingChrome(true)
                    recordingTimer.visibility = View.VISIBLE
                    recordingTimer.text = "● 0:00"
                    timerHandler.removeCallbacks(timerRunnable)
                    timerHandler.post(timerRunnable)
                    shutterButton.performHapticFeedback(
                        HapticFeedbackConstants.VIRTUAL_KEY
                    )
                }
            },
            onFinished = { file ->
                runOnUiThread { onRecordingFinished(file) }
            },
            onError = { message ->
                Log.e(TAG, "Video recording error: $message")
                runOnUiThread {
                    // onFinished(null) follows an error; show one message.
                    recordingErrorShown = true
                    Toast.makeText(this, R.string.recording_failed, Toast.LENGTH_LONG).show()
                }
            }
        )
        if (!started) {
            cleanupRecordingAudio()
            Toast.makeText(this, R.string.recording_failed, Toast.LENGTH_LONG).show()
        }
    }

    private fun onRecordingFinished(file: File?) {
        timerHandler.removeCallbacks(timerRunnable)
        recordingTimer.visibility = View.GONE
        shutterButton.isEnabled = true
        setRecordingChrome(false)
        cleanupRecordingAudio()
        if (file == null) {
            if (!recordingErrorShown) {
                Toast.makeText(this, R.string.recording_failed, Toast.LENGTH_LONG).show()
            }
            return
        }
        backgroundExecutor.execute {
            val savedUri = saveVideoToGallery(file)
            val thumbnailBitmap = videoThumbnail(file)
            file.delete()
            runOnUiThread {
                if (savedUri != null) {
                    lastCaptureUri = savedUri
                    lastCaptureIsVideo = true
                    if (thumbnailBitmap != null) {
                        lastCaptureThumbnail.setImageBitmap(thumbnailBitmap)
                        lastCaptureThumbnail.visibility = View.VISIBLE
                    }
                    shutterButton.performHapticFeedback(
                        HapticFeedbackConstants.VIRTUAL_KEY
                    )
                }
                Toast.makeText(
                    this,
                    if (savedUri != null) R.string.recording_saved
                    else R.string.recording_failed,
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    private fun cleanupRecordingAudio() {
        voiceEngine.audioTap = null
        voiceEngine.monitorMuted = false
        if (!voiceEnabled) {
            // Changer off (including switched off mid-recording): the engine
            // must stop, not keep playing the restored preset aloud.
            if (voiceEngine.isRunning) voiceEngine.stop()
            return
        }
        if (voiceEngine.isRunning) {
            // Restore exactly what she had: custom slider values if she
            // fine-tuned, else the selected preset.
            if (voiceCustomActive) {
                voiceEngine.applyCustom(
                    pitchSlider.progress / 10.0 - 8.0,
                    0.80 + toneSlider.progress / 100.0 * 0.45,
                    selectedVoicePreset.brightness,
                    selectedVoicePreset.tremorDepth
                )
            } else {
                voiceEngine.applyPreset(selectedVoicePreset)
            }
        }
    }

    private fun saveVideoToGallery(file: File): Uri? {
        val name = "LiveFaceSwap_" +
            SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".mp4"
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, name)
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(
                        MediaStore.Video.Media.RELATIVE_PATH,
                        Environment.DIRECTORY_MOVIES + "/LiveFaceSwap"
                    )
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val uri = contentResolver.insert(
                    MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values
                ) ?: return null
                contentResolver.openOutputStream(uri)?.use { out ->
                    file.inputStream().use { it.copyTo(out) }
                } ?: return null
                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                contentResolver.update(uri, values, null, null)
                uri
            } else {
                val dir = getExternalFilesDir(Environment.DIRECTORY_MOVIES) ?: return null
                val target = File(dir, name)
                file.copyTo(target, overwrite = true)
                FileProvider.getUriForFile(this, "$packageName.fileprovider", target)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Saving video failed", t)
            null
        }
    }

    private fun videoThumbnail(file: File): Bitmap? {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(file.absolutePath)
            retriever.getFrameAtTime(500_000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
        } catch (t: Throwable) {
            Log.w(TAG, "Video thumbnail failed", t)
            null
        } finally {
            try { retriever.release() } catch (_: Throwable) {}
        }
    }

    private fun shareLastCapture() {
        val uri = lastCaptureUri ?: return
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = if (lastCaptureIsVideo) "video/mp4" else "image/jpeg"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(
            Intent.createChooser(
                intent,
                getString(
                    if (lastCaptureIsVideo) R.string.share_video else R.string.share_photo
                )
            )
        )
    }

    private fun updateTorchButton() {
        if (::torchButton.isInitialized) {
            torchButton.setBackgroundResource(
                if (torchOn) R.drawable.bg_circle_button_active
                else R.drawable.bg_circle_button
            )
        }
    }

    private fun toggleTorch() {
        val activeCamera = camera ?: return
        if (!activeCamera.cameraInfo.hasFlashUnit()) {
            torchOn = false
            torchButton.visibility = View.GONE
            updateTorchButton()
            return
        }
        torchOn = !torchOn
        val requested = torchOn
        val future = activeCamera.cameraControl.enableTorch(requested)
        future.addListener({
            try {
                future.get()
            } catch (t: Throwable) {
                Log.w(TAG, "Torch toggle failed", t)
                if (torchOn == requested) {
                    torchOn = !requested
                    updateTorchButton()
                }
            }
        }, ContextCompat.getMainExecutor(this))
        updateTorchButton()
        torchButton.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
    }

    private fun tapToFocus(x: Float, y: Float) {
        val control = camera?.cameraControl ?: return
        try {
            val point = previewView.meteringPointFactory.createPoint(x, y)
            val action = FocusMeteringAction.Builder(
                point,
                FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
            ).build()
            control.startFocusAndMetering(action)
        } catch (t: Throwable) {
            Log.w(TAG, "Tap to focus failed", t)
        }
    }

    /**
     * Debug-only test harness (never active in normal use): when launched
     * via adb with `--ez lfs_debug_fake_face true`, injects a synthetic
     * source face and moving synthetic landmarks so the mesh rendering and
     * recording pipeline can be exercised on an emulator with no real face.
     * `--el lfs_debug_record_ms 5000` additionally auto-records silent video
     * for that long. Guarded by BuildConfig.DEBUG and an explicit intent
     * extra; no test material is bundled in the APK.
     */
    private fun maybeStartDebugHarness() {
        if (!BuildConfig.DEBUG) return
        if (!intent.getBooleanExtra("lfs_debug_fake_face", false)) return
        debugFakeFace = true
        Log.i(TAG, "Debug harness: synthetic face enabled")
        val source = Bitmap.createBitmap(480, 480, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(source)
        val paint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG)
        paint.color = Color.rgb(232, 184, 150)
        canvas.drawOval(90f, 40f, 390f, 440f, paint)
        paint.color = Color.rgb(40, 30, 25)
        canvas.drawCircle(175f, 200f, 22f, paint)
        canvas.drawCircle(305f, 200f, 22f, paint)
        paint.color = Color.rgb(180, 80, 90)
        canvas.drawOval(190f, 320f, 290f, 365f, paint)
        val landmarks = syntheticLandmarks(0.5f, 0.5f, 0.34f)
        sourceBitmap = source
        swapEngine.setSource(source, landmarks, Color.rgb(232, 184, 150))
        onSourceFaceLoaded(source)
        cameraFaceSeen = true
        val handler = Handler(Looper.getMainLooper())
        var tick = 0
        val feeder = object : Runnable {
            override fun run() {
                tick++
                val cx = 0.5f + 0.08f * kotlin.math.sin(tick / 18.0).toFloat()
                val cy = 0.48f + 0.04f * kotlin.math.cos(tick / 23.0).toFloat()
                // Simulate drop-and-return: face vanishes for ~1s every ~7s.
                if (tick % 210 in 150..180) {
                    swapEngine.updateTarget(null, 480, 640)
                } else {
                    swapEngine.updateTarget(syntheticLandmarks(cx, cy, 0.30f), 480, 640)
                }
                handler.postDelayed(this, 33L)
            }
        }
        handler.post(feeder)
        val recordMs = intent.getLongExtra("lfs_debug_record_ms", 0L)
        if (recordMs > 0) {
            handler.postDelayed({
                Log.i(TAG, "Debug harness: starting silent recording")
                startVideoRecording(withAudio = false)
                handler.postDelayed({
                    Log.i(TAG, "Debug harness: stopping recording")
                    videoRecorder.stop()
                }, recordMs)
            }, 1500L)
        }
    }

    /** Deterministic ellipse-distributed landmarks for the debug harness. */
    private fun syntheticLandmarks(cx: Float, cy: Float, radius: Float): FloatArray {
        val result = FloatArray(FaceMesh.VERTEX_COUNT * 2)
        for (i in 0 until FaceMesh.VERTEX_COUNT) {
            val angle = i * 2.399963 // golden angle spread
            val r = radius * kotlin.math.sqrt((i + 1).toFloat() / FaceMesh.VERTEX_COUNT)
            result[i * 2] = (cx + r * 0.78f * kotlin.math.cos(angle)).toFloat()
            result[i * 2 + 1] = (cy + r * 1.05f * kotlin.math.sin(angle)).toFloat()
        }
        return result
    }


    companion object {
        private const val TAG = "MainActivity"
        private const val MAX_PHOTO_DIMENSION = 1600
        private const val MIN_FREE_BYTES_FOR_RECORDING = 150L * 1024 * 1024
        private const val FLIP_GATE_TIMEOUT_MS = 4_000L
        private const val PREFS = "live_face_swap"
        private const val PREF_VOICE_PRESET = "voice_preset"
    }
}
