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
        for (const removedAsset of ['manifest.webmanifest', 'sw.js']) {
          await assert.rejects(
            access(path.join(outputDirectory, removedAsset)),
            (error) => typeof error === 'object' && error !== null &&
              'code' in error && error.code === 'ENOENT',
            `Removed PWA asset must not be present in the build: ${removedAsset}`
          );
        }
        console.log('Build asset verification passed: favicon exists; manifest and service worker are absent.');
      },
    },
  ],
  test: {
    environment: 'jsdom',
    include: ['src/**/*.test.jsx'],
    restoreMocks: true,
    clearMocks: true,
  },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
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
    hmr: process.env.DISABLE_HMR !== 'true',
    watch: process.env.DISABLE_HMR === 'true' ? null : {},
  },
});
