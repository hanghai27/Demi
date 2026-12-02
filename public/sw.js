const CACHE_PREFIX = 'demi-shell-';
const CACHE_NAME = 'demi-shell-v1';
const APP_SHELL = ['./index.html', './manifest.webmanifest', './favicon.svg'];
const STATIC_ASSET_PATTERN = /\.(?:js|css|mjs|wasm|svg|png|webp|ico|woff2|webmanifest)$/i;

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => cache.addAll(APP_SHELL))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys
          .filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME)
          .map((key) => caches.delete(key))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('message', (event) => {
  if (event.data?.type !== 'PRECACHE_ASSETS' || !Array.isArray(event.data.urls)) return;

  event.waitUntil((async () => {
    const scopeUrl = new URL(self.registration.scope);
    const cache = await caches.open(CACHE_NAME);
    const urls = event.data.urls.slice(0, 100).filter((value) => {
      try {
        const url = new URL(value);
        return url.origin === self.location.origin &&
          url.pathname.startsWith(scopeUrl.pathname) &&
          STATIC_ASSET_PATTERN.test(url.pathname);
      } catch {
        return false;
      }
    });

    await Promise.all(urls.map(async (value) => {
      try {
        const response = await fetch(value);
        if (response.ok && response.type === 'basic') {
          await cache.put(value, response);
        }
      } catch {
        // A failed asset fetch is retried naturally on the next page load.
      }
    }));
  })());
});

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (request.method !== 'GET') return;

  const requestUrl = new URL(request.url);
  const scopeUrl = new URL(self.registration.scope);
  if (requestUrl.origin !== self.location.origin ||
      !requestUrl.pathname.startsWith(scopeUrl.pathname)) return;

  if (request.mode === 'navigate') {
    event.respondWith((async () => {
      const cache = await caches.open(CACHE_NAME);
      try {
        const response = await fetch(request);
        if (response.ok) {
          await cache.put(new URL('./index.html', scopeUrl), response.clone());
        }
        return response;
      } catch {
        return (await cache.match(new URL('./index.html', scopeUrl))) ||
          Response.error();
      }
    })());
    return;
  }

  if (!STATIC_ASSET_PATTERN.test(requestUrl.pathname)) return;

  const cachePromise = caches.open(CACHE_NAME);
  const updatePromise = cachePromise.then(async (cache) => {
    const response = await fetch(request);
    if (response.ok && response.type === 'basic') {
      await cache.put(request, response.clone());
    }
    return response;
  });

  event.waitUntil(updatePromise.then(() => undefined).catch(() => undefined));
  event.respondWith(cachePromise.then(async (cache) => {
    const cached = await cache.match(request);
    if (cached) return cached;
    return updatePromise;
  }));
});
