import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';
import { writeFile } from 'node:fs/promises';

const total = Number.parseInt(process.env.DEMI_BENCHMARK_RECORDS || '1000000', 10);
const port = Number.parseInt(process.env.DEMI_BENCHMARK_PORT || '4174', 10);
const url = `http://127.0.0.1:${port}`;

async function stopServer(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  const exited = new Promise((resolve) => child.once('exit', resolve));
  child.kill('SIGTERM');
  const stopped = await Promise.race([exited.then(() => true), delay(5000).then(() => false)]);
  if (!stopped) {
    child.kill('SIGKILL');
    await exited;
  }
}
if (!Number.isSafeInteger(total) || total < 1) throw new RangeError('DEMI_BENCHMARK_RECORDS must be positive.');

const server = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
  stdio: 'inherit',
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
    } catch {
      // The local server may still be starting; retry on the next interval.
    }
    await delay(500);
  }
  if (!ready) throw new Error('Timed out waiting for Vite benchmark server.');

  browser = await chromium.launch({ headless: true, args: ['--enable-precise-memory-info'] });
  const page = await browser.newPage();
  const pageErrors = [];
  page.setDefaultTimeout(30 * 60 * 1000);
  page.on('console', (message) => process.stdout.write('[browser] ' + message.text() + '\\n'));
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto(url + '/benchmark.html', { waitUntil: 'domcontentloaded' });
  const cdp = await page.context().newCDPSession(page);
  let defaultQuota = null;
  try {
    defaultQuota = await cdp.send('Storage.getUsageAndQuota', { origin: url });
    await cdp.send('Storage.overrideQuotaForOrigin', {
      origin: url,
      quotaSize: 16 * 1024 * 1024 * 1024,
    });
  } catch (error) {
    process.stderr.write('Could not override Chromium origin quota: ' + error.message + '\\n');
  }
  const moduleResponse = await page.request.get(url + '/src/storage/knowledgeDatabase.js');
  if (!moduleResponse.ok()) {
    throw new Error('Vite module response ' + moduleResponse.status() + ': ' + (await moduleResponse.text()).slice(0, 4000));
  }

  const result = await page.evaluate(async ({ total, defaultQuota }) => {
    const db = await import('/src/storage/knowledgeDatabase.js');
    await db.deleteKnowledgeDatabase();
    const memory = () => performance.memory?.usedJSHeapSize ?? null;
    const memoryBefore = memory();
    const persisted = await navigator.storage?.persist?.().catch(() => false) ?? false;
    const quotaBefore = await navigator.storage?.estimate?.();
    const start = performance.now();
    let written = 0;
    let writeError = null;
    const batchSize = 1000;

    for (let offset = 0; offset < total; offset += batchSize) {
      const size = Math.min(batchSize, total - offset);
      const records = Array.from({ length: size }, (_, index) => {
        const id = offset + index;
        const topic = id % 100;
        return {
          id: `browser-bench-${String(id).padStart(8, '0')}`,
          question: `Q${id}`,
          answer: `A${id}`,
          keywords: [],
          categoryId: `b${topic}`,
          status: 'approved',
        };
      });
      try {
        await db.putKnowledgeRecords(records, { source: 'learned', batchSize });
        written += size;
      } catch (error) {
        writeError = { name: error?.name || 'Error', message: error?.message || String(error) };
        break;
      }
      if (written % 50000 === 0 || written === total) {
        console.log('Browser benchmark inserted ' + written + '/' + total);
      }
    }
    const writeMs = performance.now() - start;

    const countStart = performance.now();
    const count = await db.countKnowledgeRecords('learned');
    const countMs = performance.now() - countStart;

    const pageStart = performance.now();
    const firstPage = await db.getKnowledgePage({ source: 'learned', limit: 50 });
    const pageMs = performance.now() - pageStart;

    const ids = Array.from({ length: Math.min(100, count) }, (_, index) =>
      `browser-bench-${String((index * 7919) % Math.max(1, count)).padStart(8, '0')}`
    );
    const readStart = performance.now();
    const randomRead = await db.getKnowledgeRecordsByIds(ids, { source: 'learned' });
    const randomReadMs = performance.now() - readStart;

    const searchStart = performance.now();
    const searchResults = count
      ? await db.searchKnowledgeHybridCandidates('Q00424242', { maxCandidates: 100 })
      : [];
    const searchMs = performance.now() - searchStart;

    const quotaAfter = await navigator.storage?.estimate?.();
    let detailedMemory = null;
    try {
      if (typeof performance.measureUserAgentSpecificMemory === 'function') {
        detailedMemory = await performance.measureUserAgentSpecificMemory();
      }
    } catch (error) {
      detailedMemory = { unavailable: error?.message || String(error) };
    }
    return {
      benchmark: 'real-browser-indexeddb',
      syntheticDataOnly: true,
      datasetProfile: 'compact synthetic key-value knowledge records to isolate million-record IndexedDB scale',
      userAgent: navigator.userAgent,
      recordsRequested: total,
      recordsWritten: written,
      recordsCounted: count,
      completed: count === total,
      writeError,
      persistedStorageGranted: persisted,
      firstPageRecords: firstPage.records.length,
      randomReadRecords: randomRead.length,
      searchCandidates: searchResults.length,
      timingsMs: {
        writeBatched: Number(writeMs.toFixed(2)),
        count: Number(countMs.toFixed(2)),
        firstPage: Number(pageMs.toFixed(2)),
        randomRead100: Number(randomReadMs.toFixed(2)),
        indexedAndVectorSearch: Number(searchMs.toFixed(2)),
      },
      recordsPerSecond: Math.round(written / (writeMs / 1000)),
      memory: {
        beforeBytes: memoryBefore,
        afterBytes: memory(),
        userAgentSpecific: detailedMemory,
        note: 'Chromium performance.memory is non-standard; measureUserAgentSpecificMemory is included when supported.',
      },
      storage: {
        before: quotaBefore ?? null,
        after: quotaAfter ?? null,
        defaultQuotaBeforeOverride: defaultQuota,
        quotaOverrideBytes: 16 * 1024 * 1024 * 1024,
      },
      completedAt: new Date().toISOString(),
    };
  }, { total, defaultQuota });

  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));

  result.nodeProcessMemory = process.memoryUsage();
  await writeFile('browser-knowledge-benchmark.json', JSON.stringify(result, null, 2));
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  if (result.recordsCounted !== total || result.recordsWritten !== total ||
    result.firstPageRecords !== Math.min(50, total) ||
    result.randomReadRecords !== Math.min(100, total) || result.searchCandidates < 1) process.exitCode = 1;
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await browser?.close();
  await stopServer(server);
}
