import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';
import { writeFile } from 'node:fs/promises';

const total = Number.parseInt(process.env.DEMI_BENCHMARK_RECORDS || '1000000', 10);
const port = Number.parseInt(process.env.DEMI_BENCHMARK_PORT || '4174', 10);
const url = `http://127.0.0.1:${port}`;
if (!Number.isSafeInteger(total) || total < 1) throw new RangeError('DEMI_BENCHMARK_RECORDS must be positive.');

const server = spawn('npx', ['vite', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
  stdio: 'ignore',
  env: { ...process.env, DISABLE_HMR: 'true', GITHUB_ACTIONS: 'false', GITHUB_REPOSITORY: '' },
});
let browser;
try {
  let ready = false;
  for (let attempt = 0; attempt < 120; attempt += 1) {
    if (server.exitCode !== null) throw new Error('Vite benchmark server exited before becoming ready.');
    try {
      const response = await fetch(url);
      if (response.ok) { ready = true; break; }
    } catch {}
    await delay(500);
  }
  if (!ready) throw new Error('Timed out waiting for Vite benchmark server.');

  browser = await chromium.launch({ headless: true, args: ['--enable-precise-memory-info'] });
  const page = await browser.newPage();
  page.setDefaultTimeout(30 * 60 * 1000);
  page.on('console', (message) => process.stdout.write('[browser] ' + message.text() + '\\n'));
  page.on('pageerror', (error) => process.stderr.write('[browser error] ' + error.message + '\\n'));
  await page.goto(url + '/benchmark.html', { waitUntil: 'domcontentloaded' });
  const moduleResponse = await page.request.get(url + '/src/storage/knowledgeDatabase.js');
  if (!moduleResponse.ok()) {
    throw new Error('Vite module response ' + moduleResponse.status() + ': ' + (await moduleResponse.text()).slice(0, 4000));
  }

  const result = await page.evaluate(async ({ total }) => {
    const db = await import('/src/storage/knowledgeDatabase.js');
    await db.deleteKnowledgeDatabase();
    const memory = () => performance.memory?.usedJSHeapSize ?? null;
    const memoryBefore = memory();
    const quotaBefore = await navigator.storage?.estimate?.();
    const start = performance.now();
    let written = 0;
    const batchSize = 1000;

    for (let offset = 0; offset < total; offset += batchSize) {
      const size = Math.min(batchSize, total - offset);
      const records = Array.from({ length: size }, (_, index) => {
        const id = offset + index;
        const topic = id % 100;
        return {
          id: `browser-bench-${String(id).padStart(8, '0')}`,
          question: `Dữ liệu kiểm thử trình duyệt chủ đề ${topic}: tình huống giao thông mã ${id}`,
          answer: `Dữ liệu tổng hợp chỉ phục vụ benchmark, không phải nội dung pháp luật. Mã ${id}.`,
          keywords: ['browser-benchmark', `chude-${topic}`, 'giao thông'],
          categoryId: `benchmark-${topic}`,
          status: 'approved',
        };
      });
      await db.putKnowledgeRecords(records, { source: 'learned', batchSize });
      written += size;
    }
    const writeMs = performance.now() - start;

    const countStart = performance.now();
    const count = await db.countKnowledgeRecords('learned');
    const countMs = performance.now() - countStart;

    const pageStart = performance.now();
    const firstPage = await db.getKnowledgePage({ source: 'learned', limit: 50 });
    const pageMs = performance.now() - pageStart;

    const ids = Array.from({ length: 100 }, (_, index) =>
      `browser-bench-${String((index * 7919) % total).padStart(8, '0')}`
    );
    const readStart = performance.now();
    const randomRead = await db.getKnowledgeRecordsByIds(ids, { source: 'learned' });
    const randomReadMs = performance.now() - readStart;

    const searchStart = performance.now();
    const searchResults = await db.searchKnowledgeCandidates('tình huống giao thông mã 424242', {
      maxCandidates: 100,
    });
    const searchMs = performance.now() - searchStart;

    const quotaAfter = await navigator.storage?.estimate?.();
    return {
      benchmark: 'real-browser-indexeddb',
      syntheticDataOnly: true,
      userAgent: navigator.userAgent,
      recordsRequested: total,
      recordsWritten: written,
      recordsCounted: count,
      firstPageRecords: firstPage.records.length,
      randomReadRecords: randomRead.length,
      searchCandidates: searchResults.length,
      timingsMs: {
        writeBatched: Number(writeMs.toFixed(2)),
        count: Number(countMs.toFixed(2)),
        firstPage: Number(pageMs.toFixed(2)),
        randomRead100: Number(randomReadMs.toFixed(2)),
        indexedSearch: Number(searchMs.toFixed(2)),
      },
      recordsPerSecond: Math.round(written / (writeMs / 1000)),
      memory: {
        beforeBytes: memoryBefore,
        afterBytes: memory(),
        note: 'Chromium performance.memory is non-standard and may be null.',
      },
      storage: {
        before: quotaBefore ?? null,
        after: quotaAfter ?? null,
      },
      completedAt: new Date().toISOString(),
    };
  }, { total });

  await writeFile('browser-knowledge-benchmark.json', JSON.stringify(result, null, 2));
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  if (result.recordsCounted !== total || result.recordsWritten !== total ||
    result.firstPageRecords !== Math.min(50, total)) process.exitCode = 1;
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await browser?.close();
  server.kill('SIGTERM');
}
