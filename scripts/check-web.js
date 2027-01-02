#!/usr/bin/env node
/* Static checks for the web/PWA surface, run in CI and locally:
 * inline script syntax, manifest JSON + icon paths, service worker syntax,
 * and regression guards for shipped defects (CSS-only mirroring, webm-only
 * recording, dead-end photo rejection). */
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
let failures = 0;
function check(name, ok) {
  console.log(`${ok ? "PASS" : "FAIL"} ${name}`);
  if (!ok) failures++;
}

const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
const scripts = [...html.matchAll(/<script(?: type="module")?>([\s\S]*?)<\/script>/g)]
  .map((m) => m[1]);
check("index.html has inline scripts", scripts.length >= 2);
scripts.forEach((code, i) => {
  try {
    new Function(code.replace(/^import[^;]+;/m, ""));
    check(`inline script ${i} parses`, true);
  } catch (e) {
    check(`inline script ${i} parses (${e.message})`, false);
  }
});
check("no CSS-only mirror (captures must match preview)",
  !/canvas#out\s*\{[^}]*scaleX\(-1\)/.test(html));
check("recording tries mp4 before webm (Safari)",
  html.indexOf('"video/mp4"') !== -1 &&
  html.indexOf('"video/mp4"') < html.indexOf('"video/webm"'));
check("photo detection retries variants", html.includes("detectPhotoRobust"));
check("photo fallback alignment exists", html.includes("fallbackLandmarks"));
check("no dead-end no-face rejection",
  !html.includes("No face found in that photo. Please choose"));
check("voice natural bypass exists", html.includes("Natural = clean bypass"));
check("web zoom pill + slider exist", html.includes("zoomPill") && html.includes("zoomSlider"));
check("web zoom crops frame and landmarks together",
  html.includes("cropW = video.videoWidth / zoomRatio") &&
  html.includes("(p.x - (0.5 - 0.5 / zoomRatio)) * zoomRatio"));
check("AI load failure handled with retry", html.includes("initAi") && html.includes("aiRetry"));
check("v147 prediction clamp 0.018 horizon 30ms",
  html.includes("Math.min(30,dtMs*0.75)") && html.includes("Math.min(0.018"));
check("v147 asymmetric border capped 0.02",
  html.includes("Math.min(0.020, extNorm") && !html.includes("drawOval(1.05)"));
check("v147 pose warp far-side compression", html.includes("farW"));
check("v147 directional gradient", html.includes("leftLum"));
check("v148 blendshapes enabled + parsed",
  html.includes("outputFaceBlendshapes: !isImage") &&
  html.includes('c.categoryName === "jawOpen"') &&
  html.includes('c.categoryName === "mouthPucker"'));
check("v148 mouth cutout scaled destination-out collar",
  html.includes("cutScale") && html.includes('"destination-out"') &&
  html.includes("blur(2px)"));
check("v148 prediction lambda damping velocity gate",
  html.includes("LAMBDA=0.6") && html.includes("Math.abs(fx.dxHat)<0.015"));
check("v148 feather scaled by inter-ocular distance",
  html.includes("iodPx*0.24"));
check("v148 colour stats every 3 frames alpha 0.20",
  html.includes("frameCount % 3 === 0") && html.includes("*0.20]"));
check("v149 track hold 250ms decay 150ms",
  html.includes("lostFor <= 250") && html.includes("(lostFor - 250) / 150"));
check("v148 grain source-atop per-frame seed",
  html.includes("__grainCanvas") && html.includes("grainSeedWeb"));

try {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(root, "manifest.webmanifest"), "utf8"));
  check("manifest parses", true);
  check("manifest has icons", Array.isArray(manifest.icons) && manifest.icons.length >= 3);
  check("manifest theme/background aligned",
    manifest.theme_color === manifest.background_color);
} catch (e) {
  check(`manifest parses (${e.message})`, false);
}

const sw = fs.readFileSync(path.join(root, "sw.js"), "utf8");
try {
  new Function(sw);
  check("sw.js parses", true);
} catch (e) {
  check(`sw.js parses (${e.message})`, false);
}
check("sw caches shell files individually", sw.includes("Promise.allSettled"));
check("sw awaits cache writes", sw.includes("event.waitUntil(cache.put"));

// v1.5.1 guards: version sync across Android/web/docs/cache.
const gradle = fs.readFileSync(path.join(root, "app/build.gradle.kts"), "utf8");
const readme = fs.readFileSync(path.join(root, "README.md"), "utf8");
const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
const versionName = (gradle.match(/versionName = "([^"]+)"/) || [])[1];
const versionCode = (gradle.match(/versionCode = (\d+)/) || [])[1];
check("version is 1.5.1 / versionCode 17",
  versionName === "1.5.1" && versionCode === "17");
check("package.json version in sync", pkg.version === versionName);
check("README version + protocol in sync",
  readme.includes(`Version ${versionName} `) &&
  readme.includes(`Phone acceptance protocol (v${versionName})`));
check("sw cache bumped for release",
  sw.includes("live-face-swap-shell-v3") &&
  sw.includes("live-face-swap-runtime-v3"));
// Any decodable photo is accepted: no copy demanding a specific format.
check("no JPG/PNG demand string",
  !/(please|must|only|use|choose|upload|try)[^<]{0,40}\b(JPG|JPEG|PNG)\b/i.test(html) &&
  html.includes('accept="image/*"'));
// Flip + swap + zoom stay live during recording; file picker not AI-gated.
check("flip during recording present",
  html.includes("flipping while recording is allowed") &&
  html.includes("flipInFlight") &&
  !/id="flipBtn"[^>]*dimWhileRec/.test(html));
check("swap toggle + zoom pill live during recording",
  !/id="swap"[^>]*dimWhileRec/.test(html) &&
  !/id="zoomPill"[^>]*dimWhileRec/.test(html));
check("file input enabled immediately (not AI-gated)",
  !/id="file"[^>]*\bdisabled\b/.test(html) &&
  !html.includes('getElementById("file").disabled = false'));
check("recording guard + onerror cleanup + monitor mute",
  html.includes("recordBusy") && html.includes("recorder.onerror") &&
  html.includes("__setVoiceMonitorMuted"));

if (failures) {
  console.error(`${failures} web check(s) failed`);
  process.exit(1);
}
console.log("All web checks passed");
