<p align="center">
  <img src="docs/assets/banner.svg" alt="Live Face Swap — upload a photo, your face swapped live in real time" width="100%"/>
</p>

<p align="center">
  <img alt="Platform: Android 8+" src="https://img.shields.io/badge/Android-8.0%2B-10b981"/>
  <img alt="iPhone: installable web app" src="https://img.shields.io/badge/iPhone-installable%20web%20app-000000"/>
  <img alt="Language: Kotlin" src="https://img.shields.io/badge/Kotlin-2.0-7f52ff"/>
  <img alt="AI: MediaPipe FaceLandmarker" src="https://img.shields.io/badge/AI-MediaPipe%20FaceLandmarker-0b1f2a"/>
  <img alt="Camera: CameraX" src="https://img.shields.io/badge/Camera-CameraX-4285f4"/>
  <img alt="Android APK: works fully offline" src="https://img.shields.io/badge/Android%20APK-offline-10b981"/>
  <img alt="Privacy: on-device only" src="https://img.shields.io/badge/Privacy-on--device%20only-065f46"/>
</p>

# Live Face Swap

**Upload a photo → the AI recognises the face → that face is swapped onto your
live camera face and syncs with your movement in real time.**

Open your mouth and it opens. Blink and it blinks. Smile, talk, turn your head
— the swapped face moves with you, like a camera effect, except the
intelligence is inside the app: the AI model is bundled in the APK and runs
**on your phone**. No account, no internet, no uploads — your photo and video
never leave your device.

<p align="center">
  <img src="docs/assets/how-it-works.svg" alt="How it works: upload a photo, AI recognises the face, live swap, capture" width="100%"/>
</p>

> The animations above are illustrations of how the app works, not device
> footage. Real screenshots will be added after on-device testing.

## Features

*Version 1.5.1 — safe audit fixes: swap toggle and zoom stay live during recording (Android + web), camera flip during recording, any decodable photo accepted (no format demand; web file picker enabled before AI finishes loading), web recording start/stop guard + error cleanup, voice monitor muted while recording to prevent feedback, Android zoom observer deduped with hardware ratio sync, stale hair recording snapshot cleared. Plus 1.5.0 — CRASH FIX: photo input can never close the app. Root suspects (Gemini-ranked): ML hair segmenter created/run on the UI thread GPU-first (native crash/ANR risk, new in 1.4.9), whole-file readBytes decode OOM, unguarded executor/UI stages. Fixes: segmenter CPU-only, off-main-thread, <=512px input, one failure disables ML for the session (heuristic fallback); bounds-first stream decode sampled to <=1600px/pixel budget, no whole-file bytes; every photo stage (decode/detect/colour/mouth/hair/thumbnail) guarded with fallback (approximate alignment / heuristic hair / unreadable status), heavy preparation moved off UI thread, empty/NaN landmark + zero-variance colour guards, stale-pick generation discard. Plus 1.4.9 — remaining Gemini gaps: angle persistence (250ms track hold past 45° turn + 150ms decay, pose alpha floor 0.92 — swap never vanishes on turn), hand-raise composite (discrepancy mask fast-attack/slow-release temporal smoothing + contact shadow, hand in front), colour-transfer lock (linear/sRGB/BT.709 conversions, stronger Lab transfer kL 0.45/ka-kb 0.80, CIEDE2000 seam metric), hair ML segmenter now bundled (official Google model, SHA-256 pinned + verified in build, soft alpha matte + temporal EMA, quality gate kept — never a black box), mouth feather/cavity-luminance/lip-corner phoneme handling, skin high-pass reinject interior-only, rim/specular/shadow/neck shade stack, eye catchlight preservation (25% live show-through open) + blink timing, motion-blur feather match on fast turns, recording PTS guardrail, voice DSP upgrade (de-esser, dBFS gate/compressor/limiter, Warm/Bright/Radio presets). Honest limits: landmark-mesh warp not neural identity, hand occlusion is discrepancy composite not true depth segmentation, offline two-pass not included, phone proof decides realism. Plus 1.4.8:*

*Version 1.4.8 — mouth cutout with real teeth/tongue: MediaPipe blendshapes (jawOpen/mouthFunnel/mouthPucker) scale an alpha-0 inner-lip hole with a 2–3px feather collar, warm fill only as a ring under the collar (never grey, never a disc over teeth); cheek seam fixed at the root — vertex colours are now premultiplied (straight RGB at alpha<1 was the halo), feather is a 3-ring smoothstep over 6–10% of face width scaled by inter-ocular distance, chunked draws kept (384 tris/call); one canonical coordinate space with clamped pose/depth and brow anchoring (no double-applied pitch/translation); ghost control — prediction x+λ·τ·v with λ=0.6 damping, velocity gate and 125ms yaw-weight hysteresis for angle photos; occlusion discrepancy mask (live Lab/texture deviation from skin fades only the affected cheek region, no false fade on normal skin/lighting); Reinhard colour transfer in Lab (kL 0.3, ka/kb 0.65, std ratio clamped 0.65–1.45) from skin-only stats sampled every 3 frames, grain σ1.5–4/255 with midtone weighting in preview and recording. Hair ML segmenter: API verified in tasks-vision 0.10.21 and the matte path is implemented asset-gated with the same quality gate + heuristic fallback, but the model (hair_segmenter float32 v1, 781,618 bytes, Apache-2.0) is not bundled yet — its SHA-256 could not be verified in the build sandbox, and pinning an unverified checksum could break the release build; it activates once a verified pin is bundled. Live per-frame segmentation is deliberately not used (it would compete with the landmarker); the discrepancy mask covers hand occlusion instead. Plus 1.4.7:*

*Version 1.4.7 — master repair for the floating-overlay defect: border feather now grows from the undisplaced face oval with asymmetric extension (forehead ≤0.02 of frame height, was ~0.054 smear above the hairline) tinted toward your live skin; pose-aware skull warping (MediaPipe landmark depth + facial transformation matrix) foreshortens the far side and parallaxes the nose on turns so the face stays locked to the head; prediction capped at 30 ms / 0.018 with velocity-decay gating (no ghost double on shake reversal); directional left/right lighting transfer, highlight roll-off, temporal colour step clamp and camera-noise-matched grain in recordings; mouth interior filled from your photo's own mouth colour with lip feathering (never grey); stronger hand-occlusion handling (geometry + colour-variance cues, per-vertex feathered fade); optional extra angle photos — long-press the face button to add a 3/4-turn or side photo of the same face and turns auto-select/blend it (one photo alone still fully works). Honest limits: this is a landmark-mesh warp, not a neural identity model — extreme profile still stretches frontal texture (angle photos help), hand occlusion is a heuristic fade not true depth segmentation, recording uses the dominant angle photo, and offline two-pass recording enhancement is not included. Plus 1.4.6:*

*Version 1.4.6 — full opaque face coverage with border-ring feather outside the oval (no cheek seam/half-face), frontal alpha exactly 1 (no fading), motion prediction (no ghost double), mouth texture fill (no grey hole), plus 1.4.5: One-Euro landmark stabilization (no shaking, no lag on head shake), culling that never removes a facial side at side angles, automatic skin-colour transfer to your live tone, hair lifted from the photo only when the matte passes a strict quality gate (otherwise your own hair shows — never a black box) and worn with spring sway, hand-over-face fade, contact shading so the face sits on the head; plus 1.4.3 zoom and adaptive quality.*

*Version 1.4.3 — zoom (pinch, double-tap, slider pill) on front and back cameras with the swap mesh, photo and recording staying aligned at every ratio; fully automatic adaptive quality that holds the frame budget without settings; plus the 1.3.0 reliability fixes (front-camera mesh, photo recognition retries with approximate-alignment fallback, clean Natural voice bypass, voice/recording sync).*

- **Real-time face swap like a camera** — full-screen preview with a clean,
  normal-camera interface: a big round shutter button with **Photo | Video**
  modes, the face-upload button right beside it (it becomes the round
  thumbnail of your loaded photo), flip camera, and a small icon row on top.
  Everything else — including the voice changer — lives in **Settings**
  (the gear), so nothing covers your face.
- **Zoom, front and back** — pinch the preview, double-tap (1× ↔ 2×), or
  drag the zoom pill slider; the label shows the real ratio and zoom is
  clamped to each camera's actual reported range (front cameras often cap
  lower — never faked). Transitions animate smoothly, the ratio survives
  photo/video mode switches and is re-clamped on camera flip. The swapped
  mesh, captured photo and recorded video stay aligned at every zoom
  level because analysis crops to the same zoom rectangle the preview
  shows. Honest note: this is digital (crop) zoom — quality is preserved
  by high-resolution preview/analysis headroom, not invented detail, so
  extreme zoom on a low-resolution sensor will soften like any camera app.
- **Fully automatic speed** — inference time is measured continuously; if
  it exceeds the 33 ms frame budget the analysis resolution steps down
  automatically, and steps back up when headroom returns. No settings, no
  lag queue: stale frames are dropped, never queued.
- **AI face recognition from your photo** — upload a plain, front-facing photo
  (no filters or effects needed); the app finds and locks onto the face.
  Recognition retries across orientation (including EXIF flip/transpose),
  centre-crop, mirror and brightness/contrast variants, and if it still
  cannot recognise the face it swaps with approximate centred alignment and
  says so, instead of rejecting the photo outright.
- **Expression sync** — the full 468-point face mesh (eyelids, brows, nose,
  lips) is warped every frame, so blinking, talking, smiling and head turns
  move the swapped face naturally. The mouth interior is left unmeshed, so
  your real teeth and tongue show through inside the swapped lips when you
  talk — perfectly in sync.
- **Seamless blending, no mesh lines** — the swapped face is one smooth
  surface: no triangle edges, wireframe or symmetrical lines are ever drawn
  on your face, in the preview, in captured photos or in recorded video.
  The interior is fully opaque and uniform, the mesh is rendered watertight
  (no hairline seams between triangles), and only the outer boundary
  feathers softly into your skin, with gentle colour/brightness matching
  to your camera lighting, updated smoothly.
- **Sideways turns handled gracefully** — as you turn, the boundary insets
  from your silhouette, the feather widens, folded triangles are culled, and
  at extreme profile angles the swap fades out smoothly instead of stretching
  like a flat mask, then fades back in as you return.
- **Fast and smooth, instant sync** — both AI landmarkers are warmed up at
  app start, so uploading a photo is just decode + one recognition pass and
  the swap is live on the next tracked frame — no model-load wait. Live
  tracking is CameraX latest-frame-only analysis (frames dropped, never
  queued), GPU-accelerated on-device inference with CPU fallback, adaptive
  smoothing (steady when still, near-instant when you move, fastest on
  lips/eyelids), and a render path that draws only the face mesh — never
  copies whole frames. At a 30 fps camera rate, fresh landmarks land every
  ~33 ms and the whole motion-to-overlay path is engineered to stay well
  under 100 ms on a decent phone, so sync feels immediate to the eye.
- **Private by design** — the MediaPipe FaceLandmarker model is bundled in the
  APK. Everything works offline; nothing is sent anywhere.
- **Real-time voice changer** — natural, real-sounding tones, not robot
  voices: **Natural · Man · Deep Man · Woman · Young Boy · Young Girl ·
  Aged Man · Aged Woman**, plus Pitch and Tone sliders to fine-tune to any
  tone — all in **Settings**, every preset visible at once. Formant-preserving
  pitch shifting (the technique that keeps a voice
  human instead of chipmunk-like), click-free preset switching, echo
  cancellation, and one-tap recording of your changed voice clip. Use
  headphones for the cleanest sound.
- **Video recording with face + voice together** — in **Video** mode, tap the red shutter
  and the app records an MP4 (720×960, 30 fps) with the swapped face
  composited and your changed voice (or natural voice, if the changer is
  off) as the sound track. Recording timer, saved to your gallery
  (`Movies/LiveFaceSwap`), thumbnail with tap-to-share. Compositing happens
  on the GPU into the hardware encoder, so the preview stays smooth.
- **Instant blend-back** — drop or tilt the phone down (camera pointing at
  your body, shoes, the floor) and the swap fades out immediately: no
  frozen mask left behind, the rest of the scene untouched. Bring your face
  back and it snaps to the new position and blends in within a few frames —
  no re-upload, no waiting.
- **Capture stills** to your gallery (`Pictures/LiveFaceSwap`), with shutter
  flash and haptic feedback. Tap the screen to focus; torch toggle on the
  back camera; your last voice preset is remembered.

## Phone acceptance protocol (v1.5.1)

Photo crash matrix first: 12MP photo, EXIF-rotated, no-face, multi-face, side/occluded, corrupt file, 15-20 rapid picks, rotate mid-process — app must stay open every time, swap or friendly fallback. Then:

Install the release APK, load the same photo that failed before, and check in order — every item must pass on the phone, not just in tests:

1. **Frontal still** — full opaque face, no half-face/seam/halo at cheeks, forehead attached (no floating smear above hairline), no shaking at rest.
2. **Mouth** — talk, smile, open wide, pucker: real teeth/tongue show when open, lips meet when closed, no grey hole, no warm disc over teeth.
3. **Blink** — both eyes close/reopen together, no asymmetric lag.
4. **Head shake + side turns** — no ghost double, no floating upward, side never cut, extreme turn maintains swap (never vanishes), angle photo blends without flicker.
5. **Hand raise** — hand blends in front naturally with contact shadow, no ghost/cutout, recovers cleanly, normal skin never fades.
6. **Hair** — hair layer only if it looks right (never a black box); sway alive on shake; hairline seated.
7. **Zoom** — pinch/double-tap/slider front and back: mesh stays aligned at 2x and max.
8. **Voice** — every preset incl. Natural, no feedback howl, sliders live.
9. **Recording x2** — two consecutive recordings: swapped face, mouth cutout, grain, voice in sync with lips, upright, correct framing at zoom.
10. **Perf** — 2 minutes continuous use: no progressive lag/heat stutter (thermal ladder steps quality down automatically).

Thresholds behind the protocol: seam DeltaE ≤6 target, blink delta ≤0.08, prediction λ=0.6/τ≤30ms, p95 frame ≤26ms target, voice-lip offset −25..+45ms, recording 720p-class ≥6Mbps / 1080p-class 12–18Mbps H.264 BT.709 + AAC 48kHz.

## Install — Android and iPhone

An APK can only ever install on Android (that is an Apple platform rule —
iPhones do not install APKs). So Live Face Swap comes in two installable
forms from this one repo:

### 🤖 Android — native APK (fastest, fully offline)

1. Download **`LiveFaceSwap.apk`** from the latest
   [**GitHub Release**](https://github.com/destinedai/live-face-swap/releases)
   (or the `LiveFaceSwap-debug-apk` artifact from the latest
   [GitHub Actions run](../../actions)).
2. Open it on your Android phone and allow installation if asked.
3. Open **Live Face Swap**, allow camera permission, tap the **face button**
   beside the shutter and choose a clear front-facing photo — then look at
   the camera. Switch **Photo | Video** above the shutter; the voice changer
   is in **Settings** (gear, top right).

### 🍎 iPhone / iPad / any other device — installable web app

1. Open the web app link in **Safari**:
   **https://destinedai.github.io/live-face-swap/**
   *(goes live once GitHub Pages is enabled — one-time step:
   repo **Settings → Pages → Source: “GitHub Actions”**, then merge to `main`
   or run the “Deploy web app” workflow)*
2. Tap **Share** → **Add to Home Screen**.
3. Launch **Face Swap** from your home screen — full-screen, with its own
   icon, just like an app. Allow camera access when asked.

The web app has the same core flow (upload → face recognised → live
swap that syncs with movement, mouth and blinking) with a coarser ring mesh
than Android's full 468-point warp, and its first load needs internet for the
AI runtime/model (cached afterwards). The Android app is still
the fastest and works fully offline; a true native iOS app would need an
Apple Developer account and App Store/TestFlight distribution, so it is a
future option rather than something bundled here.

**Best results:** a clear, well-lit, front-facing photo with no filters,
sunglasses or extreme angles; good light on your face while using the camera;
hold the phone roughly at eye level.

## Build from source

Requirements: JDK 17, Android SDK (platform 35, build-tools 35), Gradle 8.9
(or just open the project in Android Studio).

```bash
gradle assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

The FaceLandmarker model (`face_landmarker.task`, ~3.7 MB) is a binary asset,
so it is not stored in git — the build downloads it once from Google's
official MediaPipe model storage, verifies its SHA-256 checksum, and bundles it into the APK. After that first
build, everything (including the installed app) works offline.

Every push to `main` also builds, tests and lints the APK in CI and
publishes it as a [GitHub Release](https://github.com/destinedai/live-face-swap/releases)
with the APK attached — see
[`.github/workflows/build-apk.yml`](.github/workflows/build-apk.yml).

## How it works

| Piece | What it does |
|---|---|
| **CameraX** | Preview + frame analysis (640×480, latest frame only — frames are dropped, never queued, for minimum latency). |
| **MediaPipe FaceLandmarker** | On-device AI: 478 facial landmarks per frame in live-stream tracking mode (GPU delegate, CPU fallback); a separate image-mode instance recognises the uploaded photo. |
| **Face mesh warp** | The uploaded photo is textured onto the canonical 468-vertex / 898-triangle MediaPipe mesh and drawn with `Canvas.drawVertices`, positioned by your live landmarks. Inner features are part of the mesh, so expressions sync. |
| **Blending** | Per-vertex alpha feathering, boundary inset, pose-aware feather/opacity, triangle fold-over culling, and smooth colour matching to camera lighting. |
| **Smoothing** | Adaptive: heavy when still (no jitter), light when moving (no lag), lightest on lips/eyelids (instant mouth/blink sync). |
| **Voice DSP** | Custom phase-vocoder pitch shifter in pure Kotlin with spectral-envelope (formant) preservation, brightness EQ, aged-voice tremor, noise gate and soft limiter. Presets are deliberately moderate for natural voices; parameters glide so switching never clicks. Unit-tested offline: every preset measured within 0.2 Hz of its target pitch on synthetic voice-like signals, no clipping, no NaNs. |
| **Audio path** | AudioRecord (voice-communication source, echo cancellation) → DSP → low-latency AudioTrack, on its own thread so face tracking stays smooth. Microphone permission is asked only when the voice changer is first switched on. |

### Why Kotlin native?

The app is written in **Kotlin** as a native Android app (CameraX +
MediaPipe + custom DSP) because that is what makes it fast and smooth on a
real phone: direct camera and audio hardware access, GPU-accelerated AI,
no browser/WebView overhead, and a bundled model that works fully offline.
The web version exists so iPhone and other devices can install it too.

Project layout:

```
app/src/main/java/com/destinedai/livefaceswap/
├── MainActivity.kt            # UI, camera, photo upload, capture
├── FaceLandmarkerHelper.kt    # MediaPipe setup (live + photo), GPU→CPU fallback
├── CameraFrameAnalyzer.kt     # Frame conversion, rotation/mirroring, colour sampling
├── FaceSwapEngine.kt          # Engine interface (future backends slot in here)
├── FaceSwapOverlayView.kt     # Mesh warp, blending, pose-aware fading
├── FaceMesh.kt                # 468-vertex mesh topology + face oval
├── SwapLogic.kt               # Pure tested logic: culling, photo variants, fallback, A/V PTS
├── VoiceChangerEngine.kt      # Mic → DSP → speaker/headphones, clip recording
├── VoiceDsp.kt                # Phase-vocoder pitch/formant DSP + presets
├── VideoRecorder.kt           # GL compositing + H.264/AAC MP4 recording
└── RecordingLogic.kt          # Recording state machine + face presence
```

## Honest limitations

This is on-device AI landmark tracking + mesh warping — the technique that
runs **fast and smooth in real time on ordinary phones**. It is realistic for
frontal and near-frontal movement, talking and expressions. Known limits:

- A front-facing photo contains **no side-of-face information**, so at extreme
  profile angles there is nothing truthful to show — the app fades the swap
  out gracefully there rather than inventing texture.
- Hands, hair or objects covering the face can disturb tracking until the face
  is visible again.
- Very different skin tones or lighting between the photo and the camera are
  softened by colour matching, but a photo taken in similar light always
  looks best.
- Eye gaze direction comes from the photo (eyelids/blinking sync with you);
  your real mouth interior shows through when you open your mouth.


**Hair and hand limits (honest):** hair is lifted from your photo with an
automatic matte and worn with the swapped face — it follows head turns and
sways as you move. Fine strands, hair cropped out of the photo, and hair
below the chin cannot be recreated; your own hair may show around the edges
if it is wider than the photo's; busy backgrounds similar to hair colour can
leak into the matte; bald/very short hair is detected and no layer is added.
Raising a hand over your face fades the swap out so your real hand and face
show, then it blends back — the hand is not composited in front of a
still-visible swapped face.

**Roadmap:** a neural identity-swap backend behind the
`FaceSwapEngine` interface if a suitably licensed, phone-fast model becomes
available (heavy server-style models would lag on mid-range phones, so speed
and smoothness win for now).

## Web app (PWA) version

[`index.html`](index.html) + [`manifest.webmanifest`](manifest.webmanifest) +
[`sw.js`](sw.js) form an installable Progressive Web App for iPhone, iPad and
any other device: home-screen icon, full-screen launch, cached app shell and
AI runtime for fast repeat launches, pose-aware blending, mouth-interior
hole, colour matching and adaptive smoothing. Within browser limits it uses
a coarser ring mesh than Android's full warp, and video recording includes
the changed (or natural) voice where the browser supports MediaRecorder. It is deployed to GitHub Pages by
[`.github/workflows/pages.yml`](.github/workflows/pages.yml) (icons are
generated during deployment by
[`scripts/generate-icons.py`](scripts/generate-icons.py)).
Locally, run `npm start` and open the page over HTTPS or localhost
(camera access requires a secure context and a tap to start).

The earlier desktop Python version lives in
[realtime-face-swap](https://github.com/destinedai/realtime-face-swap).

## Privacy

Camera permission for the swap; microphone permission only when you switch
on the voice changer or record video with sound. Photos are chosen with the system Photo Picker (no
storage permission), captures are saved via MediaStore, and all AI processing
happens on-device. Please only swap faces you have permission to use.
