import assert from 'node:assert/strict';
import { access, readFile } from 'node:fs/promises';

const html = await readFile('dist/index.html', 'utf8');
const iconMatch = html.match(/rel="icon"[^>]*href="([^"]+)"/i);

assert.ok(iconMatch, 'Built HTML must declare a favicon.');
const iconUrl = new URL(iconMatch[1], 'https://demi.invalid');
assert.ok(
  iconUrl.pathname.endsWith('/favicon.svg'),
  `Favicon must resolve to favicon.svg, received: ${iconUrl.pathname}`
);
assert.match(iconUrl.search, /(?:^|[?&])v=2(?:&|$)/, 'Favicon URL must include the cache-busting version.');

await access('dist/favicon.svg');

for (const removedAsset of ['dist/manifest.webmanifest', 'dist/sw.js']) {
  await assert.rejects(
    access(removedAsset),
    (error) => error.code === 'ENOENT',
    `Removed PWA asset must not be present in the build: ${removedAsset}`
  );
}

console.log('Build asset verification passed: favicon exists; manifest and service worker are absent.');
