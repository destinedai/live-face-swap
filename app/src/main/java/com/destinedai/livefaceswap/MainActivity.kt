package com.destinedai.livefaceswap

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.media.MediaMetadataRetriever
import android.os.Handler
import android.os.Looper
import android.os.StatFs
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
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
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.View
import android.view.WindowManager
import android.widget.Button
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
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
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
    private lateinit var swapButton: Button
    private lateinit var voicePanel: View
    private lateinit var voiceButton: Button
    private lateinit var recordVoiceButton: Button
    private lateinit var pitchSlider: SeekBar
    private lateinit var toneSlider: SeekBar
    private val voicePresetButtons = mutableListOf<Button>()
    private var selectedVoicePreset: VoicePreset = VoicePreset.ALL[0]
    private lateinit var voiceEngine: VoiceChangerEngine
    private lateinit var videoRecorder: VideoRecorder
    private lateinit var recordVideoButton: Button
    private lateinit var recordingTimer: TextView
    private lateinit var lastCaptureThumbnail: ImageView
    private lateinit var shutterFlash: View
    private lateinit var torchButton: Button
    private var camera: Camera? = null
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

    @Volatile
    private var lensFacing = CameraSelector.LENS_FACING_FRONT
    private var cameraStarted = false
    private var modelReady = false
    private var sourceBitmap: Bitmap? = null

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
        swapButton = findViewById(R.id.swapButton)
        voicePanel = findViewById(R.id.voicePanel)
        voiceButton = findViewById(R.id.voiceButton)
        recordVoiceButton = findViewById(R.id.recordVoiceButton)
        pitchSlider = findViewById(R.id.pitchSlider)
        toneSlider = findViewById(R.id.toneSlider)
        voiceEngine = VoiceChangerEngine(this)
        videoRecorder = VideoRecorder(this) { overlayView.meshSnapshot() }
        recordVideoButton = findViewById(R.id.recordVideoButton)
        recordingTimer = findViewById(R.id.recordingTimer)
        lastCaptureThumbnail = findViewById(R.id.lastCaptureThumbnail)
        shutterFlash = findViewById(R.id.shutterFlash)
        torchButton = findViewById(R.id.torchButton)
        setupVoicePanel()
        recordVideoButton.setOnClickListener { toggleVideoRecording() }
        lastCaptureThumbnail.setOnClickListener { shareLastCapture() }
        torchButton.setOnClickListener { toggleTorch() }
        overlayView.setOnTouchListener { _, event ->
            if (event.action == MotionEvent.ACTION_DOWN) tapToFocus(event.x, event.y)
            false
        }

        // FILL_CENTER matches the overlay's landmark mapping maths exactly.
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
        previewView.implementationMode = PreviewView.ImplementationMode.PERFORMANCE

        cameraExecutor = Executors.newSingleThreadExecutor()
        backgroundExecutor = Executors.newSingleThreadExecutor()

        landmarkerHelper = FaceLandmarkerHelper(
            context = this,
            onLiveResult = { landmarks, width, height ->
                if (debugFakeFace) return@FaceLandmarkerHelper
                swapEngine.updateTarget(landmarks, width, height)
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

        findViewById<Button>(R.id.uploadButton).setOnClickListener {
            pickPhoto.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        }
        swapButton.setOnClickListener {
            swapEngine.swapEnabled = !swapEngine.swapEnabled
            swapButton.text = getString(
                if (swapEngine.swapEnabled) R.string.action_swap_on else R.string.action_swap_off
            )
        }
        findViewById<Button>(R.id.flipButton).setOnClickListener {
            if (videoRecorder.isBusy) {
                Toast.makeText(this, R.string.recording_flip_disabled, Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            torchOn = false
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                CameraSelector.LENS_FACING_BACK
            } else {
                CameraSelector.LENS_FACING_FRONT
            }
            swapEngine.resetTracking()
            cameraFaceSeen = false
            torchButton.visibility =
                if (lensFacing == CameraSelector.LENS_FACING_BACK) View.VISIBLE else View.GONE
            startCamera()
        }
        findViewById<Button>(R.id.captureButton).setOnClickListener { captureStill() }
        enableCameraButton.setOnClickListener {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }

        // Load the AI model off the main thread, then guide the user.
        backgroundExecutor.execute {
            val ok = landmarkerHelper.setupLive()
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
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::voiceEngine.isInitialized) voiceEngine.stop()
        landmarkerHelper.close()
        cameraExecutor.shutdown()
        backgroundExecutor.shutdown()
    }

    // --- Voice changer -------------------------------------------------------

    private fun setupVoicePanel() {
        val savedPreset = getSharedPreferences(PREFS, MODE_PRIVATE)
            .getString(PREF_VOICE_PRESET, null)
        selectedVoicePreset = VoicePreset.ALL.firstOrNull { it.name == savedPreset }
            ?: VoicePreset.ALL[0]
        val presetRow = findViewById<LinearLayout>(R.id.voicePresetRow)
        for (preset in VoicePreset.ALL) {
            val chip = Button(this).apply {
                text = preset.name
                isAllCaps = false
                textSize = 14f
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { marginEnd = (8 * resources.displayMetrics.density).toInt() }
                setOnClickListener { selectVoicePreset(preset) }
            }
            voicePresetButtons.add(chip)
            presetRow.addView(chip)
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
                voiceEngine.applyCustom(pitchSemitones, formant)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        }
        pitchSlider.setOnSeekBarChangeListener(sliderListener)
        toneSlider.setOnSeekBarChangeListener(sliderListener)

        voiceButton.setOnClickListener {
            if (voicePanel.visibility == View.VISIBLE) {
                voicePanel.visibility = View.GONE
                voiceEngine.stop()
                recordVoiceButton.text = getString(R.string.voice_record)
                Toast.makeText(this, R.string.voice_off, Toast.LENGTH_SHORT).show()
            } else {
                voicePanel.visibility = View.VISIBLE
                if (ContextCompat.checkSelfPermission(
                        this, Manifest.permission.RECORD_AUDIO
                    ) == PackageManager.PERMISSION_GRANTED
                ) {
                    startVoiceChanger()
                } else {
                    // Microphone permission is asked only now, when she first
                    // switches the voice changer on — never at app launch.
                    requestMicPermission.launch(Manifest.permission.RECORD_AUDIO)
                }
            }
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
                if (selected) R.drawable.bg_button_primary else R.drawable.bg_button_secondary
            )
            chip.setTextColor(
                ContextCompat.getColor(
                    this, if (selected) R.color.on_accent else R.color.on_surface
                )
            )
        }
    }

    private fun startVoiceChanger() {
        voiceEngine.applyPreset(selectedVoicePreset)
        if (voiceEngine.start()) {
            Toast.makeText(this, R.string.voice_on, Toast.LENGTH_SHORT).show()
        } else {
            Toast.makeText(this, R.string.voice_start_failed, Toast.LENGTH_LONG).show()
        }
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
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                // Preview and analysis share a 4:3 aspect ratio so landmark
                // coordinates map exactly onto the preview (FILL_CENTER).
                val aspectRatioSelector = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(
                        AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                    )
                    .build()
                val preview = Preview.Builder()
                    .setResolutionSelector(aspectRatioSelector)
                    .build()
                    .also { it.surfaceProvider = previewView.surfaceProvider }

                val analysis = ImageAnalysis.Builder()
                    // Modest analysis resolution is the single biggest speed
                    // lever: landmarks stay accurate, frames stay cheap.
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(
                                AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                            )
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    Size(640, 480),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                                )
                            )
                            .build()
                    )
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                    .also {
                        it.setAnalyzer(
                            cameraExecutor,
                            CameraFrameAnalyzer(
                                isFrontCamera = {
                                    lensFacing == CameraSelector.LENS_FACING_FRONT
                                },
                                onFrame = { bitmap ->
                                    // Recorder copies the frame first (it is
                                    // the exact frame landmarks will describe),
                                    // then MediaPipe tracks it. No-op when not
                                    // recording, so preview speed is unaffected.
                                    videoRecorder.offerFrame(bitmap)
                                    landmarkerHelper.detectLive(bitmap)
                                },
                                onCameraAverageColor = { color ->
                                    if (swapEngine.hasSource) {
                                        swapEngine.updateCameraAverageColor(color)
                                    }
                                }
                            )
                        )
                    }

                val selector = CameraSelector.Builder()
                    .requireLensFacing(lensFacing)
                    .build()

                provider.unbindAll()
                camera = provider.bindToLifecycle(this, selector, preview, analysis)
                cameraStarted = true
            } catch (t: Throwable) {
                Log.e(TAG, "Camera start failed", t)
                cameraStarted = false
                Toast.makeText(this, R.string.capture_failed, Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** Handles the picked photo: decode, recognise the face, lock it in. */
    private fun onPhotoPicked(uri: Uri) {
        setStatus(R.string.status_recognising)
        backgroundExecutor.execute {
            val bitmap = decodePhoto(uri)
            if (bitmap == null) {
                runOnUiThread { setStatus(R.string.status_no_face_photo) }
                return@execute
            }
            // Make sure the model is ready even if she uploads very quickly.
            if (!landmarkerHelper.isReady) landmarkerHelper.setupLive()
            val landmarks = landmarkerHelper.detectInPhoto(bitmap)
            if (landmarks == null) {
                bitmap.recycle()
                runOnUiThread { setStatus(R.string.status_no_face_photo) }
                return@execute
            }
            val averageColor = averageFaceColor(bitmap, landmarks)
            runOnUiThread {
                val previous = sourceBitmap
                sourceBitmap = bitmap
                swapEngine.setSource(bitmap, landmarks, averageColor)
                swapEngine.swapEnabled = true
                swapButton.text = getString(R.string.action_swap_on)
                if (previous != null && previous !== bitmap) previous.recycle()
                updateStatus()
            }
        }
    }

    /**
     * Decodes the picked photo downscaled to at most [MAX_PHOTO_DIMENSION]px
     * (plenty for a face texture, much faster and lighter on memory) and
     * applies its EXIF rotation so sideways phone photos work too.
     */
    private fun decodePhoto(uri: Uri): Bitmap? {
        return try {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, bounds)
            }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

            var sampleSize = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / (sampleSize * 2) >=
                MAX_PHOTO_DIMENSION
            ) {
                sampleSize *= 2
            }
            val options = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            var bitmap = contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, options)
            } ?: return null

            // Honour EXIF orientation (photos from the gallery are often rotated).
            val rotation = contentResolver.openInputStream(uri)?.use { stream ->
                when (ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                    else -> 0f
                }
            } ?: 0f
            if (rotation != 0f) {
                val matrix = Matrix().apply { postRotate(rotation) }
                val rotated = Bitmap.createBitmap(
                    bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
                )
                if (rotated !== bitmap) bitmap.recycle()
                bitmap = rotated
            }
            if (bitmap.config != Bitmap.Config.ARGB_8888) {
                val copy = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                bitmap.recycle()
                bitmap = copy
            }
            bitmap
        } catch (t: Throwable) {
            Log.e(TAG, "Photo decode failed", t)
            null
        }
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
    private fun captureStill() {
        // Face capture works with or without a swap loaded — she may simply
        // want a photo of the moment.
        shutterFlash.alpha = 0.85f
        shutterFlash.animate().alpha(0f).setDuration(220L).start()
        recordVideoButton.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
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

        val thumbnailBitmap = Bitmap.createScaledBitmap(output, 160, 160, true)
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
                Uri.fromFile(file)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Saving capture failed", t)
            null
        }
    }

    private fun updateStatus() {
        when {
            !modelReady -> setStatus(R.string.status_loading_model)
            !swapEngine.hasSource -> setStatus(R.string.status_upload_photo)
            cameraFaceSeen -> setStatus(R.string.status_face_locked)
            else -> setStatus(R.string.status_no_face_camera)
        }
    }

    private fun setStatus(resId: Int) {
        if (resId == lastStatusRes) return
        lastStatusRes = resId
        statusText.text = getString(resId)
    }

    // --- Video recording -------------------------------------------------------

    private fun toggleVideoRecording() {
        if (videoRecorder.isRecording) {
            recordVideoButton.isEnabled = false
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
            voiceEngine.audioTap = { samples, count, _ ->
                videoRecorder.offerAudio(samples, count)
            }
        }
        val started = videoRecorder.start(
            withAudio = withAudio,
            onStarted = {
                runOnUiThread {
                    recordVideoButton.text = getString(R.string.action_stop_recording)
                    recordVideoButton.setBackgroundResource(R.drawable.bg_button_recording)
                    recordingTimer.visibility = View.VISIBLE
                    recordingTimer.text = "● 0:00"
                    timerHandler.removeCallbacks(timerRunnable)
                    timerHandler.post(timerRunnable)
                    recordVideoButton.performHapticFeedback(
                        HapticFeedbackConstants.VIRTUAL_KEY
                    )
                    Toast.makeText(this, R.string.recording_started, Toast.LENGTH_SHORT).show()
                }
            },
            onFinished = { file ->
                runOnUiThread { onRecordingFinished(file) }
            },
            onError = { message ->
                Log.e(TAG, "Video recording error: $message")
                runOnUiThread {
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
        recordVideoButton.isEnabled = true
        recordVideoButton.text = getString(R.string.action_record_video)
        recordVideoButton.setBackgroundResource(R.drawable.bg_button_record)
        cleanupRecordingAudio()
        if (file == null) {
            Toast.makeText(this, R.string.recording_failed, Toast.LENGTH_LONG).show()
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
                    recordVideoButton.performHapticFeedback(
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
        if (!voiceWasRunningBeforeRecording && voiceEngine.isRunning &&
            voicePanel.visibility != View.VISIBLE
        ) {
            voiceEngine.stop()
        }
        // If the changer was on, restore her chosen preset (recording with
        // the panel closed used Natural).
        if (voiceEngine.isRunning) voiceEngine.applyPreset(selectedVoicePreset)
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
                Uri.fromFile(target)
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

    private fun toggleTorch() {
        val control = camera?.cameraControl ?: return
        torchOn = !torchOn
        control.enableTorch(torchOn)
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
        private const val MAX_PHOTO_DIMENSION = 1024
        private const val MIN_FREE_BYTES_FOR_RECORDING = 150L * 1024 * 1024
        private const val PREFS = "live_face_swap"
        private const val PREF_VOICE_PRESET = "voice_preset"
    }
}
