/* Live Face Swap service worker.
 *
 * Caches the app shell so repeat launches are instant and the app opens
 * offline. The MediaPipe WASM + model are runtime-cached on first use, so
 * after the first successful load the swap itself can also work offline.
 * Photos and video are never cached or sent anywhere — processing is
 * entirely on-device.
 *
 * v2 fixes: shell files cached individually (one missing icon no longer
 * rejects the whole install), cache writes awaited via waitUntil,
 * network-first shell with a timeout so a hanging network cannot hang
 * the app despite a good cache, and stale-while-revalidate for the AI
 * runtime so a model update is picked up instead of served forever.
 */
const SHELL_CACHE = "live-face-swap-shell-v3"; // v1.5.1
const RUNTIME_CACHE = "live-face-swap-runtime-v3";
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
      .then((cache) => Promise.allSettled(SHELL.map((url) => cache.add(url))))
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
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);
  const isMediaPipe =
    url.hostname === "cdn.jsdelivr.net" ||
    url.hostname === "storage.googleapis.com";

  if (isMediaPipe) {
    // Stale-while-revalidate: instant from cache, refreshed in background.
    event.respondWith(
      caches.open(RUNTIME_CACHE).then(async (cache) => {
        const cached = await cache.match(event.request);
        const network = fetch(event.request)
          .then((response) => {
            if (response.ok) {
              event.waitUntil(cache.put(event.request, response.clone()));
            }
            return response;
          })
          .catch(() => cached);
        return cached || network;
      })
    );
    return;
  }

  if (url.origin === self.location.origin) {
    // Network-first with a timeout: updates arrive when online, but a
    // hanging network falls back to the cached shell instead of hanging.
    event.respondWith(
      caches.open(SHELL_CACHE).then(async (cache) => {
        const cached = await cache.match(event.request, { ignoreSearch: true });
        const network = fetch(event.request)
          .then((response) => {
            if (response.ok) {
              event.waitUntil(cache.put(event.request, response.clone()));
            }
            return response;
          })
          .catch(() => cached);
        if (!cached) return network;
        const timeout = new Promise((resolve) =>
          setTimeout(() => resolve(cached), 2500));
        return Promise.race([network, timeout]);
      })
    );
  }
});
