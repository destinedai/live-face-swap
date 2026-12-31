/* Live Face Swap service worker.
 *
 * Caches the app shell so repeat launches are instant and the app opens
 * offline. The MediaPipe WASM + model are runtime-cached on first use, so
 * after the first successful load the swap itself can also work offline.
 * Photos and video are never cached or sent anywhere — processing is
 * entirely on-device.
 */
const SHELL_CACHE = "live-face-swap-shell-v1";
const RUNTIME_CACHE = "live-face-swap-runtime-v1";
const SHELL = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-maskable-512.png",
  "./icons/apple-touch-icon.png"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE)
      .then((cache) => cache.addAll(SHELL))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys.filter((k) => k !== SHELL_CACHE && k !== RUNTIME_CACHE)
            .map((k) => caches.delete(k))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  const isMediaPipe =
    url.hostname === "cdn.jsdelivr.net" ||
    url.hostname === "storage.googleapis.com";

  if (isMediaPipe) {
    // Cache-first for the AI runtime/model: big files, version-pinned URLs.
    event.respondWith(
      caches.open(RUNTIME_CACHE).then(async (cache) => {
        const cached = await cache.match(event.request);
        if (cached) return cached;
        const response = await fetch(event.request);
        if (response.ok) cache.put(event.request, response.clone());
        return response;
      })
    );
    return;
  }

  if (url.origin === self.location.origin) {
    // Network-first for the shell so updates arrive, cache as offline fallback.
    event.respondWith(
      fetch(event.request)
        .then((response) => {
          if (response.ok) {
            const copy = response.clone();
            caches.open(SHELL_CACHE).then((cache) => cache.put(event.request, copy));
          }
          return response;
        })
        .catch(() => caches.match(event.request, { ignoreSearch: true }))
    );
  }
});
