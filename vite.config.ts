import assert from 'node:assert/strict';
import { access, readFile } from 'node:fs/promises';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

const projectRoot = path.dirname(fileURLToPath(import.meta.url));
const repositoryName = process.env.GITHUB_REPOSITORY?.split('/')[1];
const isUserOrOrganizationSite = repositoryName?.endsWith('.github.io');

const crossOriginIsolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};

const COI_SERVICE_WORKER_FILENAME = 'coi-serviceworker.js';
const COI_SERVICE_WORKER_SOURCE = `/* Demi COOP/COEP Isolation Service Worker */
self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'deregister') {
    self.registration
      .unregister()
      .then(() => self.clients.matchAll())
      .then((clients) => {
        for (const client of clients) {
          client.navigate(client.url);
        }
      })
      .catch(() => {});
  }
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') {
    return;
  }

  let requestUrl;
  try {
    requestUrl = new URL(request.url);
  } catch {
    return;
  }

  if (requestUrl.origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    fetch(request).then((response) => {
      if (
        response.status === 0 ||
        response.type === 'opaque' ||
        response.type === 'opaqueredirect'
      ) {
        return response;
      }
      const headers = new Headers(response.headers);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
      if (!headers.has('Cross-Origin-Resource-Policy')) {
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      }
      return new Response(response.body, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    })
  );
});
`;

const base =
  process.env.GITHUB_ACTIONS === 'true' &&
  repositoryName &&
  !isUserOrOrganizationSite
    ? `/${repositoryName}/`
    : '/';

export default defineConfig({
  base,
  plugins: [
    react(),
    tailwindcss(),
    {
      name: 'coi-serviceworker',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          const pathname = (req.url || '').split('?')[0];
          if (
            pathname === `${base}${COI_SERVICE_WORKER_FILENAME}` ||
            pathname === `/${COI_SERVICE_WORKER_FILENAME}`
          ) {
            res.statusCode = 200;
            res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
            res.setHeader('Service-Worker-Allowed', base);
            res.setHeader('Cache-Control', 'no-cache');
            res.end(COI_SERVICE_WORKER_SOURCE);
            return;
          }
          next();
        });
      },
      generateBundle() {
        this.emitFile({
          type: 'asset',
          fileName: COI_SERVICE_WORKER_FILENAME,
          source: COI_SERVICE_WORKER_SOURCE,
        });
      },
    },
    {
      name: 'verify-build-assets',
      apply: 'build',
      async closeBundle() {
        const outputDirectory = path.resolve(projectRoot, 'dist');
        const html = await readFile(path.join(outputDirectory, 'index.html'), 'utf8');
        const iconMatch = html.match(/rel="icon"[^>]*href="([^"]+)"/i);

        assert.ok(iconMatch, 'Built HTML must declare a favicon.');
        const iconHref = iconMatch[1];
        if (iconHref.startsWith('data:image/svg+xml,')) {
          const encodedSvg = iconHref.slice('data:image/svg+xml,'.length);
          const svg = decodeURIComponent(encodedSvg);
          assert.match(svg, /^<svg\b/i, 'Inline favicon must contain an SVG document.');
          assert.match(svg, /<\/svg>\s*$/i, 'Inline favicon SVG must be complete.');
        } else {
          const iconUrl = new URL(iconHref, 'https://demi.invalid');
          assert.ok(
            iconUrl.pathname.endsWith('/favicon.svg'),
            'Favicon must resolve to favicon.svg or a valid inline SVG, received: ' + iconUrl.pathname
          );
          assert.match(
            iconUrl.search,
            /(?:^|[?&])v=2(?:&|$)/,
            'Favicon URL must include the cache-busting version.'
          );
          await access(path.join(outputDirectory, 'favicon.svg'));
        }
        await access(path.join(outputDirectory, COI_SERVICE_WORKER_FILENAME));
        for (const removedAsset of ['manifest.webmanifest', 'sw.js']) {
          await assert.rejects(
            access(path.join(outputDirectory, removedAsset)),
            (error) => typeof error === 'object' && error !== null &&
              'code' in error && error.code === 'ENOENT',
            `Removed PWA asset must not be present in the build: ${removedAsset}`
          );
        }
        console.log('Build asset verification passed: favicon and coi-serviceworker exist; legacy PWA assets are absent.');
      },
    },
  ],
  test: {
    environment: 'jsdom',
    include: ['src/**/*.test.tsx'],
    restoreMocks: true,
    clearMocks: true,
  },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'vendor-ui',
              test: /[\\/]node_modules[\\/](?:react|react-dom|scheduler|lucide-react)[\\/]/,
              priority: 30,
            },
            {
              name: 'vendor-onnx',
              test: /[\\/]node_modules[\\/](?:@huggingface|onnxruntime-web|onnxruntime-common)[\\/]/,
              minSize: 40 * 1024,
              maxSize: 350 * 1024,
              priority: 20,
            },
            {
              name: 'vendor-sqlite',
              test: /[\\/]node_modules[\\/]@sqlite\.org[\\/]/,
              minSize: 40 * 1024,
              maxSize: 350 * 1024,
              priority: 20,
            },
            {
              name: 'vendor-large',
              test: /node_modules/,
              minSize: 40 * 1024,
              maxSize: 350 * 1024,
              priority: 10,
            },
          ],
        },
      },
    },
  },
  worker: {
    format: 'es',
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'worker-vendor-onnx',
              test: /[\\/]node_modules[\\/](?:@huggingface|onnxruntime-web|onnxruntime-common)[\\/]/,
              minSize: 40 * 1024,
              maxSize: 350 * 1024,
              priority: 20,
            },
            {
              name: 'worker-vendor-sqlite',
              test: /[\\/]node_modules[\\/]@sqlite\.org[\\/]/,
              minSize: 40 * 1024,
              maxSize: 350 * 1024,
              priority: 20,
            },
            {
              name: 'worker-vendor-large',
              test: /node_modules/,
              minSize: 40 * 1024,
              maxSize: 350 * 1024,
              priority: 10,
            },
          ],
        },
      },
    },
  },
  resolve: {
    alias: {
      '@': path.resolve(projectRoot, 'src'),
    },
  },
  server: {
    host: '0.0.0.0',
    port: 3000,
    allowedHosts: true,
    headers: crossOriginIsolationHeaders,
    hmr: process.env.DISABLE_HMR !== 'true',
    watch: process.env.DISABLE_HMR === 'true' ? null : {},
  },
  preview: {
    headers: crossOriginIsolationHeaders,
  },
});
