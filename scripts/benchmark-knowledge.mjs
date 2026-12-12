import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { mkdtemp, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';

function resolveChromiumExecutablePath() {
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    return process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  }
  const defaultExecutable = chromium.executablePath();
  if (existsSync(defaultExecutable)) return defaultExecutable;
  const legacyFallback = '/ms-playwright/chrome-headless-shell-linux64/chrome-headless-shell';
  if (existsSync(legacyFallback)) return legacyFallback;
  if (existsSync('/ms-playwright')) {
    const entries = readdirSync('/ms-playwright').filter((name) => name.startsWith('chromium_headless_shell-')).sort().reverse();
    for (const entry of entries) {
      const candidate = join('/ms-playwright', entry, 'chrome-headless-shell-linux64', 'chrome-headless-shell');
      if (existsSync(candidate)) return candidate;
    }
  }
  return undefined;
}

export function startViteServer(port) {
  return spawn(process.execPath, [
    'node_modules/vite/bin/vite.js',
    '--host',
    '127.0.0.1',
    '--port',
    String(port),
    '--strictPort',
    '--bypass-lock',
  ], {
    stdio: 'inherit',
    env: {
      ...process.env,
      DISABLE_HMR: 'true',
      GITHUB_ACTIONS: 'false',
      GITHUB_REPOSITORY: '',
    },
  });
}

async function stopServer(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;

  const exited = new Promise((resolve) => child.once('exit', resolve));
  child.kill('SIGTERM');
  const stopped = await Promise.race([
    exited.then(() => true),
    delay(5000).then(() => false),
  ]);
  if (!stopped) {
    child.kill('SIGKILL');
    await exited;
  }
}

export async function closeBrowserTest(browser, server) {
  try {
    await browser?.close();
  } finally {
    await stopServer(server);
  }
}

export async function waitForServer(child, url, {
  exitMessage,
  timeoutMessage,
  attempts = 120,
  intervalMs = 500,
}) {
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    if (child.exitCode !== null) throw new Error(exitMessage);
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // The local server may still be starting; retry on the next interval.
    }
    await delay(intervalMs);
  }
  throw new Error(timeoutMessage);
}

async function runBrowserKnowledgeBenchmark() {
const total = Number.parseInt(process.env.DEMI_BENCHMARK_RECORDS || '1000000', 10);
const benchmarkBackup = process.env.DEMI_BENCHMARK_BACKUP === '1';
const port = Number.parseInt(process.env.DEMI_BENCHMARK_PORT || '4174', 10);
const url = `http://127.0.0.1:${port}`;

if (!Number.isSafeInteger(total) || total < 1) throw new RangeError('DEMI_BENCHMARK_RECORDS must be positive.');

const server = startViteServer(port);
const profileDir = await mkdtemp(join(tmpdir(), 'demi-bench-profile-'));
let browser;
try {
  await waitForServer(server, url, {
    exitMessage: 'Vite benchmark server exited before becoming ready.',
    timeoutMessage: 'Timed out waiting for Vite benchmark server.',
  });

  const executablePath = resolveChromiumExecutablePath();
  browser = await chromium.launchPersistentContext(profileDir, {
    headless: true,
    ...(executablePath ? { executablePath } : {}),
    args: ['--enable-precise-memory-info', '--disable-dev-shm-usage', '--no-sandbox'],
  });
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
  const moduleResponse = await page.request.get(url + '/src/infrastructure/database/knowledgeDatabase.ts');
  if (!moduleResponse.ok()) {
    throw new Error('Vite module response ' + moduleResponse.status() + ': ' + (await moduleResponse.text()).slice(0, 4000));
  }

  const result = await page.evaluate(async ({ total, defaultQuota, benchmarkBackup }) => {
    // Registers the remote SQLite transport (knowledge calls proxy to the worker).
    const workerClients = await import('/src/infrastructure/workers/workerClients.ts');
    const searchClient = workerClients.createKnowledgeSearchClient();
    const db = await import('/src/infrastructure/database/knowledgeDatabase.ts');
    try {
    await db.deleteKnowledgeDatabase();
    const memory = () => performance.memory?.usedJSHeapSize ?? null;
    const memoryBefore = memory();
    const persisted = await navigator.storage?.persist?.().catch(() => false) ?? false;
    const quotaBefore = await navigator.storage?.estimate?.();
    const start = performance.now();
    let written = 0;
    let writeError = null;
    const batchSize = 2000;

    const makeBenchmarkRecord = (id) => {
      return {
        id: `browser-bench-${String(id).padStart(8, '0')}`,
        question: `record ${id}`,
        answer: `answer ${id}`,
        updatedAt: '2026-01-01T00:00:00.000Z',
      };
    };

    for (let offset = 0; offset < total; offset += batchSize) {
      const size = Math.min(batchSize, total - offset);
      const records = Array.from({ length: size }, (_, index) =>
        makeBenchmarkRecord(offset + index)
      );
      try {
        await db.putKnowledgeRecords(records, { source: 'learned', batchSize });
        written += size;
      } catch (error) {
        writeError = { name: error?.name || 'Error', message: error?.message || String(error) };
        break;
      }
      if (written % 100000 === 0 || written === total) {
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

    const flatBuildStart = performance.now();
    const demfStats = count
      ? await searchClient.syncFlatIndex({ force: true })
      : await searchClient.getFlatIndexStats();
    const flatIndexBuildMs = performance.now() - flatBuildStart;

    const query = 'record 424242';
    const lexicalStart = performance.now();
    const lexicalResults = count
      ? await db.searchKnowledgeCandidates(query, { maxCandidates: 100 })
      : [];
    const lexicalMs = performance.now() - lexicalStart;
    const vectorStart = performance.now();
    const vectorResults = count
      ? await db.searchKnowledgeVectors(query, { limit: 100 })
      : [];
    const vectorMs = performance.now() - vectorStart;
    const hybridStart = performance.now();
    const hybridResults = count
      ? await db.searchKnowledgeHybridCandidates(query, { maxCandidates: 100 })
      : [];
    const hybridMs = performance.now() - hybridStart;

    const flatSyncStart = performance.now();
    const probeId = 'browser-bench-demf-probe';
    const probeQuestion = 'demf v2 instant sync probe unique question';
    await db.putKnowledgeRecord({
      id: probeId,
      question: probeQuestion,
      answer: 'initial probe answer',
      status: 'approved',
    }, { source: 'learned' });
    const afterLearnStats = await searchClient.getFlatIndexStats();
    const afterLearnVector = await db.searchKnowledgeVectors(probeQuestion, {
      source: 'learned',
      limit: 5,
      minScore: 0.05,
    });
    await db.putKnowledgeRecord({
      id: probeId,
      question: probeQuestion,
      answer: 'edited probe answer',
      status: 'approved',
    }, { source: 'learned' });
    const afterEditVector = await db.searchKnowledgeVectors(probeQuestion, {
      source: 'learned',
      limit: 5,
      minScore: 0.05,
    });
    await db.deleteKnowledgeRecord(probeId, { source: 'learned' });
    const afterDeleteStats = await searchClient.getFlatIndexStats();
    const afterDeleteVector = await db.searchKnowledgeVectors(probeQuestion, {
      source: 'learned',
      limit: 5,
      minScore: 0.05,
    });
    const flatIncrementalSyncMs = performance.now() - flatSyncStart;
    const flatIncrementalVerified =
      afterLearnStats?.activeRecords === count + 1 &&
      afterLearnVector?.[0]?.record?.id === probeId &&
      afterLearnVector?.[0]?.retrievalBackend === 'demf-v2' &&
      afterEditVector?.[0]?.record?.answer === 'edited probe answer' &&
      afterDeleteStats?.activeRecords === count &&
      !afterDeleteVector.some((item) => item.record?.id === probeId);

    let backup = null;
    if (benchmarkBackup && count === total) {
      const backupModule = await import('/src/infrastructure/backup/knowledgeBackup.ts');
      const exportStart = performance.now();
      const reader = backupModule.createKnowledgeBackupStream().getReader();
      let bytes = 0;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        bytes += value.byteLength;
      }
      const exportMs = performance.now() - exportStart;

      const restoreStart = performance.now();
      const stageStart = performance.now();
      const backupBytes = await new Response(
        backupModule.createKnowledgeBackupStream()
      ).arrayBuffer();
      const backupFile = new File([backupBytes], 'demi-backup.ndjson', {
        type: 'application/x-ndjson',
      });
      const staged = await backupModule.stageKnowledgeRestore(backupFile, { batchSize: 1000 });
      const stageMs = performance.now() - stageStart;
      const commitStart = performance.now();
      await backupModule.commitStagedKnowledgeRestore(staged.restoreId);
      const commitMs = performance.now() - commitStart;
      const restoreMs = performance.now() - restoreStart;
      const verifyStart = performance.now();
      const restoredKnowledgeCount = await db.countKnowledgeRecords('learned');
      const sampleIds = Array.from({ length: Math.min(100, total) }, (_, index) => {
        const id = index;
        return { id, key: `browser-bench-${String(id).padStart(8, '0')}` };
      });
      const restoredSamples = await db.getKnowledgeRecordsByIds(
        sampleIds.map((sample) => sample.key),
        { source: 'learned' }
      );
      const restoredSampleIntegrity = restoredSamples.length === sampleIds.length &&
        restoredSamples.every((record, index) => {
          const id = sampleIds[index].id;
          const expected = {
            id: `browser-bench-${String(id).padStart(8, '0')}`,
            question: `record ${id}`,
            answer: `answer ${id}`,
          };
          return record.id === expected.id &&
            record.question === expected.question &&
            record.answer === expected.answer;
        });
      const restoreVerificationMs = performance.now() - verifyStart;
      backup = {
        exportMs: Number(exportMs.toFixed(2)),
        exportBytes: bytes,
        stageMs: Number(stageMs.toFixed(2)),
        commitMs: Number(commitMs.toFixed(2)),
        restoreMs: Number(restoreMs.toFixed(2)),
        restoreVerificationMs: Number(restoreVerificationMs.toFixed(2)),
        restoredRecords: staged.records,
        restoredKnowledgeCount,
        restoredSampleRecords: restoredSamples.length,
        restoredSampleIntegrity,
        rootChecksum: staged.rootChecksum,
      };
    }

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
      benchmark: 'real-browser-sqlite',
      syntheticDataOnly: true,
      datasetProfile: 'deterministic compact synthetic Q&A records with question, answer and generated search fields; intentionally minimizes fixture payload to isolate SQLite scale and write/read/search costs',
      userAgent: navigator.userAgent,
      recordsRequested: total,
      recordsWritten: written,
      recordsCounted: count,
      completed: count === total,
      writeError,
      persistedStorageGranted: persisted,
      firstPageRecords: firstPage.records.length,
      randomReadRecords: randomRead.length,
      searchCandidates: hybridResults.length,
      timingsMs: {
        writeBatched: Number(writeMs.toFixed(2)),
        count: Number(countMs.toFixed(2)),
        firstPage: Number(pageMs.toFixed(2)),
        randomRead100: Number(randomReadMs.toFixed(2)),
        flatIndexBuild: Number(flatIndexBuildMs.toFixed(2)),
        lexicalSearch: Number(lexicalMs.toFixed(2)),
        offlineVectorSearch: Number(vectorMs.toFixed(2)),
        hybridSearch: Number(hybridMs.toFixed(2)),
        flatIncrementalSync: Number(flatIncrementalSyncMs.toFixed(2)),
      },
      demfV2: {
        format: demfStats?.format ?? 'DEMF',
        version: demfStats?.version ?? 2,
        dimensions: demfStats?.dimensions ?? 128,
        activeRecords: demfStats?.activeRecords ?? 0,
        slotCount: demfStats?.slotCount ?? 0,
        slotCapacity: demfStats?.slotCapacity ?? 0,
        metaTableBytes: demfStats?.metaTableBytes ?? 0,
        utf8BlobBytes: demfStats?.utf8BlobBytes ?? 0,
        utf8UsedBytes: demfStats?.utf8UsedBytes ?? 0,
        vectorMatrixBytes: demfStats?.vectorMatrixBytes ?? 0,
        totalBufferBytes: demfStats?.totalBufferBytes ?? 0,
        vectorRetrievalBackend: vectorResults[0]?.retrievalBackend ?? null,
        incrementalSyncVerified: flatIncrementalVerified,
      },
      retrievalResults: {
        lexical: lexicalResults.length,
        vector: vectorResults.length,
        hybrid: hybridResults.length,
      },
      backup,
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
    } finally {
      searchClient.dispose();
    }
  }, { total, defaultQuota, benchmarkBackup });

  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));

  result.nodeProcessMemory = process.memoryUsage();
  await writeFile('browser-knowledge-benchmark.json', JSON.stringify(result, null, 2));
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  if (result.recordsCounted !== total || result.recordsWritten !== total ||
    result.firstPageRecords !== Math.min(50, total) ||
    result.randomReadRecords !== Math.min(100, total) || result.searchCandidates < 1 ||
    result.demfV2?.version !== 2 || result.demfV2?.activeRecords !== total ||
    result.demfV2?.incrementalSyncVerified !== true ||
    (benchmarkBackup && result.backup?.restoredKnowledgeCount !== total)) process.exitCode = 1;
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  try {
    await closeBrowserTest(browser, server);
  } finally {
    await rm(profileDir, { recursive: true, force: true }).catch(() => {});
  }
}
}

async function runPretrainedEmbeddingBrowserTest() {
const port = Number.parseInt(process.env.DEMI_MODEL_TEST_PORT || '4175', 10);
const url = `http://127.0.0.1:${port}`;

const server = startViteServer(port);
let browser;
try {
  await waitForServer(server, url, {
    exitMessage: 'Vite server exited before model test.',
    timeoutMessage: 'Timed out waiting for Vite model-test server.',
  });

  browser = await chromium.launch({ headless: true, args: ['--enable-precise-memory-info', '--disable-dev-shm-usage', '--no-sandbox'] });
  const context = await browser.newContext();
  const page = await context.newPage();
  const pageErrors = [];
  page.setDefaultTimeout(30 * 60 * 1000);
  page.on('console', (message) => {
    if (/modelProgress|semanticCheck/.test(message.text())) process.stdout.write('[browser] ' + message.text() + '\\n');
  });
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto(url + '/benchmark.html', { waitUntil: 'domcontentloaded' });

  const online = await page.evaluate(async () => {
    await import('/src/infrastructure/workers/workerClients.ts');
    const model = await import('/src/engines/retrieval/embeddingEngine.ts');
    let lastProgressBucket = -1;
    const installed = await model.installPretrainedEmbeddingModel((event) => {
      if (event.status === 'progress_total') {
        const bucket = Math.floor(event.progress / 10);
        if (bucket > lastProgressBucket) {
          lastProgressBucket = bucket;
          console.log(JSON.stringify({ modelProgress: event.status, progress: event.progress }));
        }
      }
    });
    const texts = [
      'A recursive function calls itself with a smaller input until it reaches a base case.',
      'Hàm đệ quy gọi lại chính nó với đầu vào nhỏ hơn cho đến khi gặp điều kiện dừng.',
      'Cây xanh phát triển khỏe mạnh khi được tưới nước đều đặn.',
    ];
    const vectors = await model.embedTextsPretrained(texts);
    const database = await import('/src/infrastructure/database/knowledgeDatabase.ts');
    await database.deleteKnowledgeDatabase();
    await database.setKnowledgeMetadata('pretrained-embedding-v1', {
      ready: true,
      model: installed.model,
      dtype: installed.dtype,
      dimensions: installed.dimensions,
    });
    await database.putKnowledgeRecords([
      {
        id: 'recursion-english',
        question: 'How does a recursive function work?',
        answer: texts[0],
        status: 'approved',
      },
      {
        id: 'recursion-vietnamese',
        question: 'Hàm đệ quy hoạt động như thế nào?',
        answer: texts[1],
        status: 'approved',
      },
      {
        id: 'tree-care',
        question: 'Cách chăm sóc cây xanh',
        answer: texts[2],
        status: 'approved',
      },
    ], { source: 'learned' });

    // Exercise the twelfth legacy writer with the actual pretrained model loaded.
    const barrierToken = await database.acquireKnowledgeWriteBarrier();
    let rebuildBlockedByBarrier = false;
    try {
      await database.rebuildPretrainedEmbeddingIndex({ batchSize: 16 });
    } catch (error) {
      rebuildBlockedByBarrier = /writes are paused/i.test(error?.message || '');
    } finally {
      await database.releaseKnowledgeWriteBarrier(barrierToken);
    }
    if (!rebuildBlockedByBarrier) {
      throw new Error('Pretrained embedding rebuild bypassed the legacy write barrier.');
    }

    const vectorResults = await database.searchPretrainedKnowledgeVectors(texts[0], {
      source: 'learned',
      limit: 5,
      candidateLimit: 100,
      minScore: -1,
    });
    const vectorSearchIds = vectorResults.map((item) => item.record.id);
    const vectorSearchScores = vectorResults.map((item) => item.score);
    const cosine = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
    const relatedCosine = cosine(vectors[0], vectors[1]);
    const unrelatedCosine = cosine(vectors[0], vectors[2]);
    console.log(JSON.stringify({ semanticCheck: { relatedCosine, unrelatedCosine } }));
    return {
      installed,
      dimensions: vectors.map((vector) => vector.length),
      relatedCosine,
      unrelatedCosine,
      vectorSearchIds,
      vectorSearchScores,
      rebuildBlockedByBarrier,
      storage: await navigator.storage?.estimate?.() ?? null,
      userAgent: navigator.userAgent,
    };
  });
  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));
  assert.equal(online.installed.ready, true);
  assert.equal(online.rebuildBlockedByBarrier, true,
    'Pretrained embedding rebuild must use the legacy write barrier.');
  assert.deepEqual(online.dimensions, [384, 384, 384]);
  assert.ok(Number.isFinite(online.relatedCosine) && Number.isFinite(online.unrelatedCosine));
  assert.ok(online.relatedCosine > online.unrelatedCosine,
    'Related English and Vietnamese explanations should rank above unrelated text');
  assert.equal(online.vectorSearchIds[0], 'recursion-english',
    'Indexed pretrained vector search should rank the matching concept first');

  await context.route('**/*', async (route) => {
    const requestUrl = route.request().url();
    if (requestUrl.startsWith(url) || requestUrl.startsWith('data:') || requestUrl.startsWith('blob:')) {
      await route.continue();
    } else {
      await route.abort('internetdisconnected');
    }
  });
  await page.reload({ waitUntil: 'domcontentloaded' });
  const offline = await page.evaluate(async () => {
    await import('/src/infrastructure/workers/workerClients.ts');
    const model = await import('/src/engines/retrieval/embeddingEngine.ts');
    const vectors = await model.embedTextsPretrained([
      'Hàm đệ quy tự gọi lại để giải quyết bài toán nhỏ hơn.',
      'A separate cached-model verification sentence.',
    ]);
    const database = await import('/src/infrastructure/database/knowledgeDatabase.ts');
    const vectorResults = await database.searchPretrainedKnowledgeVectors(
      'A recursive function calls itself with a smaller input until it reaches a base case.',
      { source: 'learned', limit: 5, candidateLimit: 100, minScore: -1 }
    );
    return {
      available: Array.isArray(vectors),
      dimensions: vectors?.map((vector) => vector.length) ?? [],
      vectorSearchIds: vectorResults.map((item) => item.record.id),
      vectorSearchScores: vectorResults.map((item) => item.score),
    };
  });
  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));
  assert.equal(offline.available, true, 'Cached model must load with all external network requests blocked');
  assert.deepEqual(offline.dimensions, [384, 384]);
  assert.equal(offline.vectorSearchIds[0], 'recursion-english',
    'Pretrained vector search must still work with all external requests blocked');

  const report = {
    benchmark: 'real-chromium-pretrained-embedding',
    model: online.installed,
    onlineValidation: {
      dimensions: online.dimensions,
      vectorSearchIds: online.vectorSearchIds,
      vectorSearchScores: online.vectorSearchScores,
      relatedCosine: online.relatedCosine,
      unrelatedCosine: online.unrelatedCosine,
      semanticOrderingPassed: online.relatedCosine > online.unrelatedCosine,
    },
    offlineValidation: {
      externalNetworkBlocked: true,
      cachedModelLoaded: offline.available,
      dimensions: offline.dimensions,
      vectorSearchIds: offline.vectorSearchIds,
      vectorSearchScores: offline.vectorSearchScores,
    },
    storage: online.storage,
    userAgent: online.userAgent,
    completedAt: new Date().toISOString(),
  };
  const { writeFile } = await import('node:fs/promises');
  await writeFile('pretrained-embedding-browser-test.json', JSON.stringify(report, null, 2));
  process.stdout.write(JSON.stringify(report, null, 2) + '\\n');
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await closeBrowserTest(browser, server);
}
}

async function runBrowserStorageTest() {
const port = Number.parseInt(process.env.DEMI_STORAGE_TEST_PORT || '4176', 10);
const url = `http://127.0.0.1:${port}`;
const server = startViteServer(port);
let browser;
try {
  await waitForServer(server, url, {
    exitMessage: 'Vite server exited before storage browser test.',
    timeoutMessage: 'Timed out waiting for storage browser test server.',
  });

  browser = await chromium.launch({ headless: true, args: ['--disable-dev-shm-usage', '--no-sandbox'] });
  const context = await browser.newContext();
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto(url + '/benchmark.html', { waitUntil: 'domcontentloaded' });

  const result = await page.evaluate(async () => {
    // Registers the remote SQLite transport (knowledge calls proxy to the worker).
    await import('/src/infrastructure/workers/workerClients.ts');
    const databaseModule = await import('/src/infrastructure/database/knowledgeDatabase.ts');
    const backupModule = await import('/src/infrastructure/backup/knowledgeBackup.ts');
    const storageModule = await import('/src/utils/chatStorage.ts');
    const barrierModule = await import('/src/infrastructure/database/generationIndexing.ts');

    await databaseModule.deleteKnowledgeDatabase();
    await databaseModule.openKnowledgeDatabase();

    // A fresh SQLite store must bootstrap generation mode cleanly.
    const freshStatus = await databaseModule.getGenerationCutoverStatus({ verifyChecksum: true });
    if (freshStatus.cutover?.mode !== 'generation' || !freshStatus.activeHealth?.ok) {
      throw new Error('Generation cutover status was not initialized cleanly on a fresh store.');
    }

    // The durable write barrier must fence knowledge writes on the SQLite store.
    const barrierToken = await databaseModule.acquireKnowledgeWriteBarrier();
    let nativeWriterBlocked = false;
    try {
      try {
        await databaseModule.putKnowledgeRecord({
          id: 'native-barrier-blocked',
          question: 'Barrier should block this write?',
          answer: 'A held migration lease must reject the writer.',
        }, { source: 'learned' });
      } catch (error) {
        nativeWriterBlocked = /writes are paused/i.test(error?.message || '');
      }
    } finally {
      await databaseModule.releaseKnowledgeWriteBarrier(barrierToken);
    }
    if (!nativeWriterBlocked) {
      throw new Error('A knowledge write bypassed the durable migration barrier.');
    }
    await databaseModule.putKnowledgeRecord({
      id: 'native-post-barrier-write',
      question: 'Generation write resumes after barrier release?',
      answer: 'Generation writes must succeed cleanly after barrier release.',
    }, { source: 'learned' });
    const postBarrierMatches = await databaseModule.searchKnowledgeCandidates(
      'Generation write resumes after barrier release?'
    );
    if (!postBarrierMatches.some((record) => record.id === 'native-post-barrier-write')) {
      throw new Error('SQLite Generation write failed after barrier release.');
    }

    // A stale embedding snapshot must not replace a newer record's user content.
    const embeddingSnapshotInput = {
      id: 'native-embedding-race',
      question: 'Embedding snapshot question?',
      answer: 'Original answer.',
      aliases: ['original alias'],
      keywords: ['original keyword'],
    };
    await databaseModule.putKnowledgeRecord(embeddingSnapshotInput, { source: 'learned' });
    const embeddingSnapshot = (await databaseModule.getKnowledgeRecordsByIds(
      [embeddingSnapshotInput.id],
      { source: 'learned' }
    ))[0];
    await databaseModule.putKnowledgeRecord({
      ...embeddingSnapshot,
      answer: 'Updated answer from another tab.',
    }, { source: 'learned' });
    const latestEmbeddingRecord = (await databaseModule.getKnowledgeRecordsByIds(
      [embeddingSnapshotInput.id],
      { source: 'learned' }
    ))[0];
    const staleEmbeddingMerge = databaseModule.mergePretrainedEmbeddingIntoCurrentRecord(
      latestEmbeddingRecord,
      embeddingSnapshot,
      { pretrainedEmbedding: new Int8Array([1, 2]), pretrainedVectorKeys: ['1:+'] }
    );
    if (staleEmbeddingMerge !== null ||
      latestEmbeddingRecord.answer !== 'Updated answer from another tab.') {
      throw new Error('Stale embedding snapshot overwrote a newer record.');
    }

    // Lifecycle metadata APIs must not mutate barrier or generation pointers.
    for (const reservedKey of [
      barrierModule.LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY,
      barrierModule.GENERATION_CUTOVER_KEY,
      'knowledge:active-generation',
    ]) {
      let rejected = false;
      try {
        await databaseModule.setKnowledgeMetadata(reservedKey, null);
      } catch (error) {
        rejected = /reserved for database lifecycle management/i.test(error?.message || '');
      }
      if (!rejected) throw new Error(`Metadata setter accepted reserved key ${reservedKey}.`);
    }

    const storage = globalThis.window.localStorage;
    storageModule.saveLearningSettings({ learningCount: 4 }, storage);
    storage.setItem(storageModule.LEARNED_KEY, JSON.stringify([{
      id: 'stale-mirror-entry',
      question: 'Stale mirror?',
      answer: 'Must be purged on restore.',
    }]));
    await databaseModule.putKnowledgeRecord({
      id: 'real-browser-current',
      question: 'Current native data?',
      answer: 'Preserve this on a failed commit.',
    }, { source: 'learned' });

    const bundledKnowledge = { suggestedQuestions: [], legalSources: [], qaData: [] };
    const replacement = {
      id: 'real-browser-replacement',
      question: 'Restored native data?',
      answer: 'Committed through the SQLite store.',
      keywords: ['restored'],
      status: 'approved',
    };
    const makeBackup = (learningCount = 11) => {
      const tempStorage = globalThis.window.localStorage;
      const backupObj = storageModule.createFullBackup(
        bundledKnowledge,
        tempStorage,
        {
          [storageModule.LEARNED_KEY]: [replacement],
          [storageModule.LEARNING_SETTINGS_KEY]: { learningCount },
        },
        { versions: [], reviews: [] },
      );
      return storageModule.parseFullBackup(JSON.stringify(backupObj));
    };

    await backupModule.restoreFullBackupData(
      makeBackup(11),
      bundledKnowledge,
      { storage }
    );
    const restored = await databaseModule.searchKnowledgeCandidates('Restored native data?');
    if (!restored.some((record) => record.id === replacement.id)) {
      throw new Error('Full restore did not commit data to the SQLite store.');
    }
    if (storage.getItem(storageModule.LEARNED_KEY) !== null ||
      storageModule.loadLearningSettings(storage).learningCount !== 11) {
      throw new Error('Full restore did not purge deprecated mirror keys or restore active settings.');
    }

    const rollbackRecord = {
      id: 'real-browser-rollback-current',
      question: 'Keep current data on abort?',
      answer: 'Must survive an aborted SQLite transaction.',
    };
    await databaseModule.putKnowledgeRecord(rollbackRecord, { source: 'learned' });
    const beforeRollback = storage.getItem(storageModule.LEARNING_SETTINGS_KEY);
    // Inject a failure into the first knowledge_records INSERT inside the
    // SQLite worker so the restore transaction aborts mid-commit.
    await barrierModule.remoteKnowledgeStoreInvoke('sqliteArmStatementFailure', [{
      pattern: 'INSERT OR REPLACE INTO knowledge_records',
      times: 1,
      message: 'Injected restore commit failure.',
    }]);
    let injectedFailure = true;
    let restoreRejected = false;
    try {
      await backupModule.restoreFullBackupData(
        makeBackup(99),
        bundledKnowledge,
        { storage }
      );
    } catch {
      restoreRejected = true;
    } finally {
      await barrierModule.remoteKnowledgeStoreInvoke('sqliteDisarmStatementFailure', []);
    }
    if (!restoreRejected || !injectedFailure) {
      throw new Error('SQLite transaction abort did not reject the restore.');
    }
    if (storage.getItem(storageModule.LEARNING_SETTINGS_KEY) !== beforeRollback) {
      throw new Error('localStorage did not roll back after the transaction abort.');
    }
    const retained = await databaseModule.searchKnowledgeCandidates(rollbackRecord.question);
    if (!retained.some((record) => record.id === rollbackRecord.id)) {
      throw new Error('Transaction abort changed active SQLite data.');
    }

    const cutoverFirst = await databaseModule.enableGenerationCutover({ verifyChecksum: true });
    if (cutoverFirst.cutover?.mode !== 'generation' || !cutoverFirst.cutover?.activeGenerationId || !cutoverFirst.health?.ok) {
      throw new Error('Failed to activate native browser generation snapshot.');
    }
    const firstGenId = cutoverFirst.cutover.activeGenerationId;
    await databaseModule.putKnowledgeRecord({
      id: 'native-gen-parity-1',
      question: 'Native generation snapshot test?',
      answer: 'Generation mode stores and searches records cleanly.',
    }, { source: 'learned' });
    const cutoverSecond = await databaseModule.enableGenerationCutover({ verifyChecksum: true });
    if (cutoverSecond.cutover?.activeGenerationId === firstGenId || !cutoverSecond.health?.ok) {
      throw new Error('Second cutover did not create a distinct verified active generation.');
    }
    const rolledBack = await databaseModule.rollbackActiveGeneration(firstGenId);
    if (rolledBack.activeGenerationId !== firstGenId) {
      throw new Error('Browser generation rollback did not restore the target generation.');
    }

    await databaseModule.deleteKnowledgeDatabase();
    return {
      sqliteWasm: true,
      generationAdapterVerified: true,
      generationModeInitialized: true,
      nativeWriteBarrierVerified: true,
      postBarrierGenerationWriteVerified: true,
      staleEmbeddingMergeRejected: true,
      reservedMetadataKeysProtected: true,
      fullRestoreCommitted: true,
      abortedCommitRolledBack: true,
      generationCutoverAndRollbackVerified: true,
    };
  });

  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await closeBrowserTest(browser, server);
}
}

const seriesRecords = Number.parseInt(process.env.DEMI_BENCHMARK_RECORDS || '1000000', 10);
const seriesRepetitions = Number.parseInt(process.env.DEMI_BENCHMARK_REPETITIONS || '3', 10);
const seriesIncludeBackupRestore = process.env.DEMI_BENCHMARK_BACKUP === '1';
const seriesWarmups = 1;
const seriesWarmupRecords = Math.min(seriesRecords, 10000);

if (!Number.isSafeInteger(seriesRecords) || seriesRecords < 1) {
  throw new RangeError('DEMI_BENCHMARK_RECORDS must be a positive safe integer.');
}
if (!Number.isSafeInteger(seriesRepetitions) || seriesRepetitions < 1 || seriesRepetitions > 10) {
  throw new RangeError('DEMI_BENCHMARK_REPETITIONS must be between 1 and 10.');
}

async function removeReportIfPresent(filename) {
  await unlink(filename).catch((error) => {
    if (error.code !== 'ENOENT') throw error;
  });
}

async function clearPreviousSeriesReports() {
  const reports = [
    'browser-knowledge-benchmark.json',
    'browser-knowledge-benchmark-series.json',
    ...Array.from({ length: seriesWarmups }, (_, index) =>
      `browser-knowledge-benchmark-warmup-${index + 1}.json`
    ),
    // Remove the full supported range so lowering seriesRepetitions cannot leave old samples.
    ...Array.from({ length: 10 }, (_, index) =>
      `browser-knowledge-benchmark-sample-${index + 1}.json`
    ),
  ];
  await Promise.all(reports.map(removeReportIfPresent));
}

async function runBrowserBenchmark(index, label, {
  backupRestore = seriesIncludeBackupRestore,
  recordCount = seriesRecords,
} = {}) {
  // A failed series must never leave artifacts that look like current results.
  await removeReportIfPresent('browser-knowledge-benchmark.json');

  return new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      ['scripts/benchmark-knowledge.mjs', '--browser'],
      {
        stdio: 'inherit',
        env: {
          ...process.env,
          DEMI_BENCHMARK_RECORDS: String(recordCount),
          DEMI_BENCHMARK_BACKUP: backupRestore ? '1' : '0',
        },
      }
    );

    child.once('error', reject);
    child.once('close', async (code, signal) => {
      if (code !== 0) {
        reject(new Error(`Browser benchmark ${label} failed (code=${code}, signal=${signal ?? 'none'}).`));
        return;
      }

      try {
        const raw = await readFile('browser-knowledge-benchmark.json', 'utf8');
        const report = JSON.parse(raw);
        if (report.recordsRequested !== recordCount ||
            report.recordsWritten !== recordCount ||
            report.recordsCounted !== recordCount ||
            report.completed !== true) {
          throw new Error(`Benchmark ${label} did not complete the requested ${recordCount} records.`);
        }
        if (backupRestore &&
            (report.backup?.restoredKnowledgeCount !== recordCount ||
             report.backup?.restoredRecords !== recordCount ||
             report.backup?.restoredSampleIntegrity !== true ||
             report.backup?.restoredSampleRecords !== Math.min(100, recordCount) ||
             !/^[a-f0-9]{64}$/.test(report.backup?.rootChecksum || '') ||
             !Number.isFinite(report.backup?.exportBytes) || report.backup.exportBytes <= 0 ||
             !Number.isFinite(report.backup?.restoreVerificationMs))) {
          throw new Error(`Benchmark ${label} did not verify restored record counts, sample contents, and the backup checksum.`);
        }
        if (typeof report.userAgent !== 'string' || report.userAgent.length === 0) {
          throw new Error(`Benchmark ${label} is missing the Chromium user agent.`);
        }
        const requiredTimings = [
          'writeBatched', 'count', 'firstPage', 'randomRead100',
          'flatIndexBuild', 'lexicalSearch', 'offlineVectorSearch', 'hybridSearch', 'flatIncrementalSync',
        ];
        for (const timing of requiredTimings) {
          if (!Number.isFinite(report.timingsMs?.[timing])) {
            throw new Error(`Benchmark ${label} is missing a valid ${timing} timing.`);
          }
        }
        if (report.demfV2?.version !== 2 ||
            report.demfV2?.activeRecords !== recordCount ||
            report.demfV2?.incrementalSyncVerified !== true) {
          throw new Error(`Benchmark ${label} did not verify FlatKnowledgeIndexBuffer (DEMF v2) parity.`);
        }
        if (!Number.isFinite(report.recordsPerSecond) || report.recordsPerSecond <= 0) {
          throw new Error(`Benchmark ${label} is missing a valid recordsPerSecond value.`);
        }
        if (backupRestore &&
            (!Number.isFinite(report.backup?.exportMs) ||
             !Number.isFinite(report.backup?.stageMs) ||
             !Number.isFinite(report.backup?.commitMs) ||
             !Number.isFinite(report.backup?.restoreMs))) {
          throw new Error(`Benchmark ${label} is missing export, staging, commit, or restore timing data.`);
        }

        const filename = `browser-knowledge-benchmark-${label}.json`;
        await writeFile(filename, JSON.stringify(report, null, 2));
        resolve({ index, label, filename, report });
      } catch (error) {
        reject(error);
      }
    });
  });
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(sorted.length * fraction) - 1)];
}

function summarize(samples, selector) {
  const values = samples.map(selector).filter(Number.isFinite);
  if (values.length !== samples.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
  return {
    samples: values,
    median: Number(median.toFixed(2)),
    p95: Number(percentile(values, 0.95).toFixed(2)),
    min: Number(sorted[0].toFixed(2)),
    max: Number(sorted.at(-1).toFixed(2)),
  };
}

async function runBrowserBenchmarkSeries() {
await clearPreviousSeriesReports();

const completed = [];
for (let index = 1; index <= seriesWarmups; index += 1) {
  // Warm up write/read/search paths, but do not repeat the expensive full restore.
  // Restore remains enabled for every measured sample below.
  const result = await runBrowserBenchmark(index, `warmup-${index}`, {
    backupRestore: false,
    recordCount: seriesWarmupRecords,
  });
  completed.push(result);
  process.stdout.write(`Completed warm-up ${index}/${seriesWarmups}.\n`);
}

const samples = [];
for (let index = 1; index <= seriesRepetitions; index += 1) {
  const result = await runBrowserBenchmark(index, `sample-${index}`);
  samples.push(result);
  process.stdout.write(`Completed measured run ${index}/${seriesRepetitions}.\n`);
}

const userAgents = new Set(samples.map(({ report }) => report.userAgent));
if (userAgents.size !== 1) {
  throw new Error('Measured runs used different browser user agents; refusing to aggregate incomparable results.');
}

const metric = (selector) => summarize(samples, selector);
const summary = {
  benchmark: 'chromium-sqlite-repeat-series',
  syntheticDataOnly: true,
  records: seriesRecords,
  backupRestoreIncluded: seriesIncludeBackupRestore,
  warmupBackupRestoreIncluded: false,
  warmupRuns: seriesWarmups,
  warmupRecords: seriesWarmupRecords,
  measuredRuns: seriesRepetitions,
  aggregation: 'median and nearest-rank p95 across measured runs; warm-up excluded. With three measured samples, p95 equals the maximum sample and is descriptive, not a stable tail-latency estimate.',
  environment: {
    node: process.version,
    userAgent: samples[0]?.report.userAgent ?? null,
  },
  metricsMs: {
    writeBatched: metric((item) => item.report.timingsMs?.writeBatched),
    count: metric((item) => item.report.timingsMs?.count),
    firstPage: metric((item) => item.report.timingsMs?.firstPage),
    randomRead100: metric((item) => item.report.timingsMs?.randomRead100),
    flatIndexBuild: metric((item) => item.report.timingsMs?.flatIndexBuild),
    lexicalSearch: metric((item) => item.report.timingsMs?.lexicalSearch),
    offlineVectorSearch: metric((item) => item.report.timingsMs?.offlineVectorSearch),
    hybridSearch: metric((item) => item.report.timingsMs?.hybridSearch),
    flatIncrementalSync: metric((item) => item.report.timingsMs?.flatIncrementalSync),
    backupExport: metric((item) => item.report.backup?.exportMs),
    restoreStaging: metric((item) => item.report.backup?.stageMs),
    restoreCommit: metric((item) => item.report.backup?.commitMs),
    restore: metric((item) => item.report.backup?.restoreMs),
    restoreVerification: metric((item) => item.report.backup?.restoreVerificationMs),
  },
  recordsPerSecond: metric((item) => item.report.recordsPerSecond),
  memoryBytes: {
    jsHeapBefore: metric((item) => item.report.memory?.beforeBytes),
    jsHeapAfter: metric((item) => item.report.memory?.afterBytes),
    demfBufferBytes: metric((item) => item.report.demfV2?.totalBufferBytes),
  },
  backupIntegrity: seriesIncludeBackupRestore ? {
    rootChecksums: samples.map(({ report }) => report.backup?.rootChecksum ?? null),
    allChecksumsValid: samples.every(({ report }) =>
      /^[a-f0-9]{64}$/.test(report.backup?.rootChecksum || '')
    ),
    allRestoredSamplesValid: samples.every(({ report }) =>
      report.backup?.restoredSampleIntegrity === true &&
      report.backup?.restoredSampleRecords === Math.min(100, seriesRecords)
    ),
  } : null,
  runs: [
    ...completed.map(({ label, filename }) => ({ label, filename, measured: false })),
    ...samples.map(({ label, filename }) => ({ label, filename, measured: true })),
  ],
  completedAt: new Date().toISOString(),
};

if (seriesIncludeBackupRestore && !summary.metricsMs.restore) {
  throw new Error('Restore timings are missing; refusing to publish an incomplete baseline.');
}

await writeFile('browser-knowledge-benchmark-series.json', JSON.stringify(summary, null, 2));
process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);

}

const mode = process.argv[2] || '--browser';
const runners = {
  '--browser': runBrowserKnowledgeBenchmark,
  '--test-embedding': runPretrainedEmbeddingBrowserTest,
  '--test-storage': runBrowserStorageTest,
  '--series': runBrowserBenchmarkSeries,
};
const runner = runners[mode];
if (!runner) throw new Error(`Unknown benchmark mode: ${mode}`);
await runner();
