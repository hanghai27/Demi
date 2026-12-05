import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { writeFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium } from 'playwright';

export function startViteServer(port) {
  return spawn(process.execPath, [
    'node_modules/vite/bin/vite.js',
    '--host',
    '127.0.0.1',
    '--port',
    String(port),
    '--strictPort',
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
let browser;
try {
  await waitForServer(server, url, {
    exitMessage: 'Vite benchmark server exited before becoming ready.',
    timeoutMessage: 'Timed out waiting for Vite benchmark server.',
  });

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
  const moduleResponse = await page.request.get(url + '/src/infrastructure/database/knowledgeDatabase.js');
  if (!moduleResponse.ok()) {
    throw new Error('Vite module response ' + moduleResponse.status() + ': ' + (await moduleResponse.text()).slice(0, 4000));
  }

  const result = await page.evaluate(async ({ total, defaultQuota, benchmarkBackup }) => {
    const db = await import('/src/infrastructure/database/knowledgeDatabase.js');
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

    let backup = null;
    if (benchmarkBackup && count === total) {
      const backupModule = await import('/src/infrastructure/backup/knowledgeBackup.js');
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
      const staged = await backupModule.stageKnowledgeRestore({
        stream: () => backupModule.createKnowledgeBackupStream(),
      }, { batchSize: 1000 });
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
      benchmark: 'real-browser-indexeddb',
      syntheticDataOnly: true,
      datasetProfile: 'deterministic compact synthetic Q&A records with question, answer and generated search fields; intentionally minimizes fixture payload to isolate IndexedDB scale and write/read/search costs',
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
        lexicalSearch: Number(lexicalMs.toFixed(2)),
        offlineVectorSearch: Number(vectorMs.toFixed(2)),
        hybridSearch: Number(hybridMs.toFixed(2)),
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
  }, { total, defaultQuota, benchmarkBackup });

  if (pageErrors.length) throw new Error('Browser page errors: ' + pageErrors.join(' | '));

  result.nodeProcessMemory = process.memoryUsage();
  await writeFile('browser-knowledge-benchmark.json', JSON.stringify(result, null, 2));
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  if (result.recordsCounted !== total || result.recordsWritten !== total ||
    result.firstPageRecords !== Math.min(50, total) ||
    result.randomReadRecords !== Math.min(100, total) || result.searchCandidates < 1 ||
    (benchmarkBackup && result.backup?.restoredKnowledgeCount !== total)) process.exitCode = 1;
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await closeBrowserTest(browser, server);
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

  browser = await chromium.launch({ headless: true, args: ['--enable-precise-memory-info'] });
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
    const model = await import('/src/engines/retrieval/pretrainedEmbedding.js');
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
    const database = await import('/src/infrastructure/database/knowledgeDatabase.js');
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
    const barrierModule = await import('/src/infrastructure/database/legacyKnowledgeWriteBarrier.js');
    const barrierDatabase = await database.openKnowledgeDatabase();
    const barrierToken = await barrierModule.acquireLegacyKnowledgeWriteBarrier(barrierDatabase);
    let rebuildBlockedByBarrier = false;
    try {
      await database.rebuildPretrainedEmbeddingIndex({ batchSize: 16 });
    } catch (error) {
      rebuildBlockedByBarrier = /writes are paused/i.test(error?.message || '');
    } finally {
      await barrierModule.releaseLegacyKnowledgeWriteBarrier(barrierDatabase, barrierToken);
    }
    if (!rebuildBlockedByBarrier) {
      throw new Error('Pretrained embedding rebuild bypassed the legacy write barrier.');
    }

    const cutover = await database.enableGenerationCutover({
      verifyChecksum: true,
      dualWriteLegacy: true,
    });
    if (!cutover.health?.ok) throw new Error('Embedding API generation cutover failed integrity verification.');
    const rebuilt = await database.rebuildPretrainedEmbeddingIndex({ batchSize: 2 });
    if (rebuilt.processed !== 3 || rebuilt.total !== 3) {
      throw new Error('Generation-routed pretrained embedding rebuild did not process all records.');
    }
    const parityAfterRebuild = await database.verifyShadowParity({
      sampleQuery: texts[0],
      pageSize: 2,
    });
    if (!parityAfterRebuild.inSync) {
      throw new Error('Pretrained embedding rebuild diverged across storage adapters: ' +
        parityAfterRebuild.diffs.join('; '));
    }

    const cleared = await database.clearPretrainedEmbeddingIndex({ batchSize: 2 });
    if (cleared.processed !== 3) {
      throw new Error('Generation-routed pretrained embedding clear did not process all records.');
    }
    const clearedSearch = await database.searchPretrainedKnowledgeVectors(texts[0], {
      source: 'learned',
      limit: 5,
      candidateLimit: 100,
      minScore: -1,
    });
    if (clearedSearch !== null) {
      throw new Error('Pretrained vector search remained enabled after clearing its index metadata.');
    }

    await database.setKnowledgeMetadata('pretrained-embedding-v1', {
      ready: true,
      model: installed.model,
      dtype: installed.dtype,
      dimensions: installed.dimensions,
    });
    const rebuiltAgain = await database.rebuildPretrainedEmbeddingIndex({ batchSize: 2 });
    if (rebuiltAgain.processed !== 3) {
      throw new Error('Pretrained embedding rebuild did not recover after an explicit re-enable.');
    }
    const parityAfterRebuildAgain = await database.verifyShadowParity({
      sampleQuery: texts[0],
      pageSize: 2,
    });
    if (!parityAfterRebuildAgain.inSync) {
      throw new Error('Rebuilt pretrained embedding index failed generation parity: ' +
        parityAfterRebuildAgain.diffs.join('; '));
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
    const model = await import('/src/engines/retrieval/pretrainedEmbedding.js');
    const vectors = await model.embedTextsPretrained([
      'Hàm đệ quy tự gọi lại để giải quyết bài toán nhỏ hơn.',
      'A separate cached-model verification sentence.',
    ]);
    const database = await import('/src/infrastructure/database/knowledgeDatabase.js');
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

async function runBrowserIndexedDBTest() {
const port = Number.parseInt(process.env.DEMI_INDEXEDDB_TEST_PORT || '4176', 10);
const url = `http://127.0.0.1:${port}`;
const server = startViteServer(port);
let browser;
try {
  await waitForServer(server, url, {
    exitMessage: 'Vite server exited before IndexedDB browser test.',
    timeoutMessage: 'Timed out waiting for IndexedDB browser test server.',
  });

  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext();
  const page = await context.newPage();
  const concurrentPage = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  concurrentPage.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto(url + '/benchmark.html', { waitUntil: 'domcontentloaded' });
  await concurrentPage.goto(url + '/benchmark.html', { waitUntil: 'domcontentloaded' });
  await page.exposeFunction('writeConcurrentKnowledgeDuringRestore', async () =>
    concurrentPage.evaluate(async () => {
      const db = await import('/src/infrastructure/database/knowledgeDatabase.js');
      await db.putKnowledgeRecord({
        id: 'concurrent-tab-learned',
        question: 'Concurrent tab write during staged restore?',
        answer: 'This acknowledged write must survive the restore.',
        status: 'approved',
      }, { source: 'learned' });
      return true;
    })
  );

  const result = await page.evaluate(async () => {
    const databaseModule = await import('/src/infrastructure/database/knowledgeDatabase.js');
    const backupModule = await import('/src/features/backup/backupService.js');
    const streamModule = await import('/src/infrastructure/backup/knowledgeBackup.js');
    const storageModule = await import('/src/utils/chatStorage.js');
    const barrierModule = await import('/src/infrastructure/database/legacyKnowledgeWriteBarrier.js');
    if (Object.prototype.toString.call(globalThis.indexedDB) !== '[object IDBFactory]') {
      throw new Error('Test is not using the browser native IndexedDB factory.');
    }

    // Exercise the generation adapter against Chromium's native IndexedDB,
    // independently from the production v13 database used by the restore test.
    const generationModule = await import('/src/infrastructure/database/generationIndexing.js');
    const { getOfflineVectorKeys } = await import('/src/engines/retrieval/offlineEmbedding.js');
    const generationDatabaseName = 'demi-generation-native-browser-test';
    await new Promise((resolve, reject) => {
      const deletion = globalThis.indexedDB.deleteDatabase(generationDatabaseName);
      deletion.onsuccess = resolve;
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Stale generation browser test database is blocked.'));
    });
    const generationOpen = globalThis.indexedDB.open(generationDatabaseName, 1);
    generationOpen.onupgradeneeded = () => {
      generationOpen.result.createObjectStore('metadata', { keyPath: 'key' });
      generationModule.createGenerationStores({
        database: generationOpen.result,
        transaction: generationOpen.transaction,
      });
    };
    const generationDatabase = await new Promise((resolve, reject) => {
      generationOpen.onsuccess = () => resolve(generationOpen.result);
      generationOpen.onerror = () => reject(generationOpen.error);
    });
    try {
      const generationOne = new generationModule.GenerationKnowledgeRepository(
        generationDatabase,
        'native-generation-1'
      );
      const generationTwo = new generationModule.GenerationKnowledgeRepository(
        generationDatabase,
        'native-generation-2'
      );
      await generationOne.putRecords([{
        id: 'native-record',
        source: 'learned',
        question: 'Generation native obsolete update?',
        answer: 'Initial generation record.',
        aliases: ['initial alias'],
        pretrainedVectorKeys: ['initial-pretrained'],
        status: 'approved',
      }]);
      await generationOne.putRecords([{
        id: 'native-record',
        source: 'learned',
        question: 'Generation native current update?',
        answer: 'Updated generation record.',
        aliases: ['updated alias'],
        pretrainedVectorKeys: ['updated-pretrained'],
        status: 'approved',
      }]);
      await generationTwo.putRecords([{
        id: 'native-record',
        source: 'learned',
        question: 'Isolated generation native?',
        answer: 'Other generation record.',
        status: 'approved',
      }]);

      const initialVectorKeys = getOfflineVectorKeys(
        'Generation native obsolete update? Initial generation record. initial alias'
      );
      const updatedVectorKeys = getOfflineVectorKeys(
        'Generation native current update? Updated generation record. updated alias'
      );
      const removedVectorKey = initialVectorKeys.find((key) => !updatedVectorKeys.includes(key));
      const updatedVectorKey = updatedVectorKeys[0];
      if (!removedVectorKey) {
        throw new Error('The replaced generation record must have at least one old-only vector key.');
      }
      const generationCheckResults = {
        obsolete: (await generationOne.searchByToken('obsolete')).length,
        current: (await generationOne.searchByToken('current')).length,
        native: (await generationOne.searchByToken('native', { source: 'learned' })).length,
        isolated: (await generationTwo.searchByToken('isolated')).length,
        otherCurrent: (await generationTwo.searchByToken('current')).length,
        initialAlias: (await generationOne.searchByAlias('initial alias')).length,
        updatedAlias: (await generationOne.searchByAlias('updated alias')).length,
        initialVector: (await generationOne.searchByVectorKey(removedVectorKey)).length,
        updatedVector: (await generationOne.searchByVectorKey(updatedVectorKey)).length,
        initialPretrained: (await generationOne.searchByPretrainedVectorKey('initial-pretrained')).length,
        updatedPretrained: (await generationOne.searchByPretrainedVectorKey('updated-pretrained')).length,
        otherAlias: (await generationTwo.searchByAlias('updated alias')).length,
        otherVector: (await generationTwo.searchByVectorKey(updatedVectorKey)).length,
        otherPretrained: (await generationTwo.searchByPretrainedVectorKey('updated-pretrained')).length,
      };
      const expectedGenerationChecks = {
        obsolete: 0, current: 1, native: 1, isolated: 1, otherCurrent: 0,
        initialAlias: 0, updatedAlias: 1, initialVector: 0, updatedVector: 1,
        initialPretrained: 0, updatedPretrained: 1, otherAlias: 0,
        otherVector: 0, otherPretrained: 0,
      };
      if (Object.entries(expectedGenerationChecks).some(([key, value]) =>
        generationCheckResults[key] !== value
      )) {
        throw new Error(`Native generation update or lookup isolation invariant failed: ${JSON.stringify(generationCheckResults)}`);
      }

      await generationOne.putRecords([
        { id: 'native-pending-a', source: 'learned', question: 'approval filter pending a', answer: 'pending', status: 'pending_review' },
        { id: 'native-pending-b', source: 'learned', question: 'approval filter pending b', answer: 'pending', status: 'rejected' },
        { id: 'native-approved-c', source: 'learned', question: 'approval filter approved c', answer: 'approved', status: 'approved' },
        { id: 'native-approved-d', source: 'learned', question: 'approval filter approved d', answer: 'approved', status: 'approved' },
      ]);
      const approvedAfterFilteredPostings = await generationOne.searchByToken(
        'approval',
        { approvedOnly: true, limit: 1 }
      );
      if (approvedAfterFilteredPostings.length !== 1 ||
        approvedAfterFilteredPostings[0].id !== 'native-approved-c') {
        throw new Error('Native generation approvedOnly filtering was applied after the result limit.');
      }

      const nativeVersion = {
        source: 'learned',
        recordId: 'native-record',
        versionId: 'native-v1',
        content: { id: 'native-record', answer: 'historical' },
        recordedAt: '2026-01-01T00:00:00.000Z',
        status: 'superseded',
      };
      const nativeProposal = {
        proposalId: 'native-review-1',
        source: 'learned',
        recordId: 'native-record',
        originalRecord: { id: 'native-record', answer: 'current' },
        proposedRecord: { id: 'native-record', answer: 'proposed' },
        basedOnVersionId: 'native-v1',
        status: 'pending_review',
        createdAt: '2026-01-02T00:00:00.000Z',
      };
      await generationOne.putVersions([nativeVersion]);
      await generationOne.putReviewProposals([nativeProposal]);
      if ((await generationOne.getVersions('learned', 'native-record')).length !== 1 ||
        (await generationTwo.getVersions('learned', 'native-record')).length !== 0 ||
        (await generationOne.getReviewProposals({ status: 'pending_review' })).length !== 1 ||
        (await generationTwo.getReviewProposals()).length !== 0) {
        throw new Error('Native generation history or review isolation failed.');
      }
      await generationOne.updateReviewStatus(
        'native-review-1',
        'rejected',
        { reviewedAt: '2026-01-03T00:00:00.000Z' }
      );
      const rejectedProposals = await generationOne.getReviewProposals({ status: 'rejected' });
      if (rejectedProposals.length !== 1 || rejectedProposals[0].status !== 'rejected' ||
        (await generationOne.getReviewProposals({ status: 'pending_review' })).length !== 0) {
        throw new Error('Native generation review status transition failed.');
      }

      // Source replacement must remove stale records and their inverted postings.
      await generationOne.putRecords([{
        id: 'custom-old',
        source: 'custom',
        question: 'Obsolete custom source entry?',
        answer: 'Old custom answer.',
        status: 'approved',
      }]);
      await generationOne.replaceSource('custom', [{
        id: 'custom-new',
        question: 'Replacement custom source entry?',
        answer: 'New custom answer.',
        status: 'approved',
      }]);
      if (await generationOne.getRecord('custom', 'custom-old') !== null ||
        !(await generationOne.getRecord('custom', 'custom-new')) ||
        (await generationOne.searchByToken('obsolete', { source: 'custom' })).length !== 0 ||
        (await generationOne.searchByToken('replacement', { source: 'custom' })).length !== 1) {
        throw new Error('Generation source replacement left stale records or postings.');
      }

      // Pack replacement must preserve the pack namespace and remove stale postings.
      await generationOne.replacePack('pack-one', [
        { id: 'first', question: 'First pack record?', answer: 'First answer.', status: 'approved' },
        { id: 'second', question: 'Second pack record?', answer: 'Second answer.', status: 'approved' },
      ]);
      await generationOne.replacePack('pack-one', [
        { id: 'second', question: 'Updated second pack record?', answer: 'Updated second answer.', status: 'approved' },
      ]);
      if (await generationOne.getRecord('pack', 'pack-one:first') !== null ||
        !(await generationOne.getRecord('pack', 'pack-one:second')) ||
        (await generationOne.searchByToken('first', { source: 'pack' })).length !== 0 ||
        (await generationOne.searchByToken('updated', { source: 'pack' })).length !== 1) {
        throw new Error('Generation pack replacement left stale records or postings.');
      }
      await generationOne.removePack('pack-one');
      if (await generationOne.getRecord('pack', 'pack-one:second') !== null ||
        (await generationOne.searchByToken('updated', { source: 'pack' })).length !== 0) {
        throw new Error('Generation pack removal left records or inverted postings.');
      }

      // A continuation cursor must remain scoped to its generation and source.
      await generationOne.putRecords([
        { id: 'page-a', source: 'learned', question: 'Page alpha record?', answer: 'Alpha.', status: 'approved' },
        { id: 'page-b', source: 'learned', question: 'Page beta record?', answer: 'Beta.', status: 'approved' },
      ]);
      const firstGenerationPage = await generationOne.getPage({
        source: 'learned', limit: 1, approvedOnly: false,
      });
      const secondGenerationPage = await generationOne.getPage({
        source: 'learned', afterId: firstGenerationPage.nextCursor,
        limit: 1, approvedOnly: false,
      });
      if (firstGenerationPage.records.length !== 1 ||
        secondGenerationPage.records.length !== 1 ||
        firstGenerationPage.records[0].id === secondGenerationPage.records[0].id ||
        firstGenerationPage.generationId !== 'native-generation-1' ||
        secondGenerationPage.generationId !== 'native-generation-1') {
        throw new Error('Generation page continuation crossed or repeated its snapshot.');
      }

      await generationOne.deleteRecord('learned', 'native-record');
      if (await generationOne.getRecord('learned', 'native-record') !== null ||
        (await generationOne.searchByToken('native')).length !== 0 ||
        (await generationTwo.searchByToken('native')).length !== 1) {
        throw new Error('Native generation deletion or cross-generation isolation failed.');
      }

      // The cross-tab generation restore fence must reject writes from every
      // ordinary repository while the restore owner can still build its snapshot.
      const generationBarrier = await generationModule.acquireGenerationWriteBarrier(generationDatabase);
      let generationWriterBlocked = false;
      try {
        await generationOne.putRecord({
          id: 'blocked-during-generation-restore',
          source: 'learned',
          question: 'This write must wait for restore.',
          answer: 'The generation barrier is active.',
        });
      } catch (error) {
        generationWriterBlocked = /writes are paused/i.test(error?.message || '');
      } finally {
        await generationModule.releaseGenerationWriteBarrier(generationDatabase, generationBarrier);
      }
      if (!generationWriterBlocked) {
        throw new Error('A generation writer bypassed the atomic restore barrier.');
      }
    } finally {
      generationDatabase.close();
      await new Promise((resolve, reject) => {
        const deletion = globalThis.indexedDB.deleteDatabase(generationDatabaseName);
        deletion.onsuccess = resolve;
        deletion.onerror = () => reject(deletion.error);
        deletion.onblocked = () => reject(new Error('Generation browser test database deletion is blocked.'));
      });
    }

    await databaseModule.deleteKnowledgeDatabase();
    await new Promise((resolve, reject) => {
      const request = globalThis.indexedDB.open(databaseModule.KNOWLEDGE_DB_NAME, 1);
      request.onupgradeneeded = () => {
        const store = request.result.createObjectStore(databaseModule.KNOWLEDGE_STORE, {
          keyPath: ['source', 'id'],
        });
        store.createIndex('source', 'source', { unique: false });
        store.createIndex('normalizedQuestion', 'normalizedQuestion', { unique: false });
        store.createIndex('normalizedAliases', 'normalizedAliases', { unique: false, multiEntry: true });
        store.createIndex('tokens', 'tokens', { unique: false, multiEntry: true });
        store.createIndex('categoryId', 'categoryId', { unique: false });
        store.createIndex('packId', 'packId', { unique: false });
        store.createIndex('status', 'status', { unique: false });
        store.put({
          id: 'real-browser-legacy',
          source: 'learned',
          question: 'Legacy knowledge in native IndexedDB?',
          answer: 'This record must survive the real version upgrade.',
          normalizedQuestion: 'legacy knowledge in native indexeddb',
          normalizedAliases: [],
          tokens: ['legacy', 'knowledge', 'native', 'indexeddb'],
          categoryId: 'general',
          packId: null,
          status: 'approved',
        });
      };
      request.onsuccess = () => {
        request.result.close();
        resolve();
      };
      request.onerror = () => reject(request.error);
    });

    const upgradedDatabase = await databaseModule.openKnowledgeDatabase();
    if (upgradedDatabase.version !== 15) {
      throw new Error(`Expected database version 15, received ${upgradedDatabase.version}.`);
    }
    const upgradedRecord = (await databaseModule.searchKnowledgeCandidates(
      'Legacy knowledge in native IndexedDB?'
    )).find((record) => record.id === 'real-browser-legacy');
    if (!upgradedRecord) throw new Error('Legacy record was lost during the native database upgrade.');
    const baselineVersions = await databaseModule.getKnowledgeVersions(
      'real-browser-legacy',
      { source: 'learned' }
    );
    if (baselineVersions.length !== 1) {
      throw new Error('Native upgrade did not retain the legacy record version.');
    }

    // Exercise the cross-tab write fence with two independent native IndexedDB connections.
    const barrierDatabase = await databaseModule.openKnowledgeDatabase();
    const secondConnectionRequest = globalThis.indexedDB.open(
      databaseModule.KNOWLEDGE_DB_NAME,
      databaseModule.KNOWLEDGE_DB_VERSION || 15
    );
    const secondConnection = await new Promise((resolve, reject) => {
      secondConnectionRequest.onsuccess = () => resolve(secondConnectionRequest.result);
      secondConnectionRequest.onerror = () => reject(secondConnectionRequest.error);
    });
    const barrierToken = await barrierModule.acquireLegacyKnowledgeWriteBarrier(barrierDatabase);
    let nativeWriterBlocked = false;
    try {
      const blockedTransaction = barrierModule.createLegacyKnowledgeWriteTransaction(
        secondConnection,
        [databaseModule.KNOWLEDGE_STORE]
      );
      const blockedDone = databaseModule.transactionResult(blockedTransaction);
      blockedTransaction.objectStore(databaseModule.KNOWLEDGE_STORE).put({
        id: 'native-barrier-blocked',
        source: 'learned',
        question: 'Native barrier should block this write?',
        answer: 'A held migration lease must reject the writer.',
      });
      try {
        await blockedDone;
      } catch (error) {
        nativeWriterBlocked = /writes are paused/i.test(error?.message || '');
      }
    } finally {
      await barrierModule.releaseLegacyKnowledgeWriteBarrier(barrierDatabase, barrierToken);
      secondConnection.close();
    }
    if (!nativeWriterBlocked) {
      throw new Error('A second native IndexedDB connection bypassed the durable migration barrier.');
    }
    const revisionBeforeNativeWrite = await barrierModule.getLegacyKnowledgeWriteRevision(barrierDatabase);
    await databaseModule.putKnowledgeRecord({
      id: 'native-barrier-revision',
      question: 'Native barrier revision should advance?',
      answer: 'A successful write and its revision must commit together.',
    }, { source: 'learned' });
    const revisionAfterNativeWrite = await barrierModule.getLegacyKnowledgeWriteRevision(barrierDatabase);
    if (revisionAfterNativeWrite !== revisionBeforeNativeWrite + 1) {
      throw new Error('Native IndexedDB legacy write did not advance its source revision exactly once.');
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
      throw new Error('Native IndexedDB stale embedding snapshot overwrote a newer record.');
    }

    // Compatibility metadata APIs must not mutate barrier or generation pointers.
    for (const reservedKey of [
      barrierModule.LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY,
      barrierModule.LEGACY_KNOWLEDGE_WRITE_REVISION_KEY,
      'knowledge:active-generation',
      'knowledge:generation-write-barrier',
    ]) {
      let rejected = false;
      try {
        await databaseModule.setKnowledgeMetadata(reservedKey, null);
      } catch (error) {
        rejected = /reserved for database lifecycle management/i.test(error?.message || '');
      }
      if (!rejected) throw new Error(`Native metadata setter accepted reserved key ${reservedKey}.`);
    }

    const storage = globalThis.window.localStorage;
    const previousLegacyValue = JSON.stringify([{
      id: 'real-browser-current',
      question: 'Current native data?',
      answer: 'Preserve this on a failed commit.',
    }]);
    storage.setItem(storageModule.LEARNED_KEY, previousLegacyValue);
    await databaseModule.putKnowledgeRecord({
      id: 'real-browser-current',
      question: 'Current native data?',
      answer: 'Preserve this on a failed commit.',
    }, { source: 'learned' });

    const bundledKnowledge = { suggestedQuestions: [], legalSources: [], qaData: [] };
    const replacement = {
      id: 'real-browser-replacement',
      question: 'Restored native data?',
      answer: 'Committed through actual browser IndexedDB.',
      keywords: ['restored'],
      status: 'approved',
    };
    const makeBackup = () => storageModule.parseFullBackup(JSON.stringify(
      storageModule.createFullBackup(
        bundledKnowledge,
        storage,
        { [storageModule.LEARNED_KEY]: [replacement] },
        { versions: [], reviews: [] },
      )
    ));

    await backupModule.restoreFullBackupData(
      makeBackup(),
      bundledKnowledge,
      { storage }
    );
    const restored = await databaseModule.searchKnowledgeCandidates('Restored native data?');
    if (!restored.some((record) => record.id === replacement.id)) {
      throw new Error('Full restore did not commit data to native IndexedDB.');
    }

    const rollbackRecord = {
      id: 'real-browser-rollback-current',
      question: 'Keep current data on abort?',
      answer: 'Must survive an aborted native transaction.',
    };
    await databaseModule.putKnowledgeRecord(rollbackRecord, { source: 'learned' });
    const beforeRollback = storage.getItem(storageModule.LEARNED_KEY);
    const originalPut = globalThis.IDBObjectStore.prototype.put;
    let injectedFailure = false;
    globalThis.IDBObjectStore.prototype.put = function (...args) {
      const request = originalPut.apply(this, args);
      if (this.name === databaseModule.KNOWLEDGE_STORE && !injectedFailure) {
        injectedFailure = true;
        queueMicrotask(() => this.transaction.abort());
      }
      return request;
    };
    let restoreRejected = false;
    try {
      await backupModule.restoreFullBackupData(
        makeBackup(),
        bundledKnowledge,
        { storage }
      );
    } catch {
      restoreRejected = true;
    } finally {
      globalThis.IDBObjectStore.prototype.put = originalPut;
    }
    if (!restoreRejected || !injectedFailure) {
      throw new Error('Native transaction abort did not reject the restore.');
    }
    if (storage.getItem(storageModule.LEARNED_KEY) !== beforeRollback) {
      throw new Error('localStorage did not roll back after the native transaction abort.');
    }
    const retained = await databaseModule.searchKnowledgeCandidates(rollbackRecord.question);
    if (!retained.some((record) => record.id === rollbackRecord.id)) {
      throw new Error('Native transaction abort changed active IndexedDB data.');
    }

    // Cut over a real v15 database and compare every record, version, and
    // review page against the legacy stores before exercising generation restore.
    await databaseModule.putKnowledgeRecord({
      id: 'parity-record',
      question: 'Generation API parity record?',
      answer: 'This record must survive migration and restore.',
      status: 'approved',
    }, { source: 'learned' });
    await databaseModule.createKnowledgeReviewProposal({
      recordId: 'parity-record',
      source: 'learned',
      proposedRecord: {
        id: 'parity-record',
        question: 'Generation API parity record?',
        answer: 'A reviewed replacement answer.',
        status: 'approved',
      },
      similarity: 0.91,
    });
    const cutover = await databaseModule.enableGenerationCutover({
      verifyChecksum: true,
      dualWriteLegacy: true,
    });
    if (!cutover.health?.ok) throw new Error('Native dual-write migration did not pass integrity verification.');
    const parityBeforeRestore = await databaseModule.verifyShadowParity({
      sampleQuery: 'Generation API parity record?',
      pageSize: 2,
    });
    if (!parityBeforeRestore.inSync) {
      throw new Error('Generation API parity failed before restore: ' + parityBeforeRestore.diffs.join('; '));
    }

    // Exercise the public v13-compatible database API after cutover, not only
    // the repository adapter. Dual-write is enabled here so the legacy snapshot
    // remains a comparison oracle for each completed mutation.
    const routedByIds = await databaseModule.getKnowledgeRecordsByIds(
      ['parity-record'], { source: 'learned' }
    );
    const routedPage = await databaseModule.getKnowledgePage({
      source: 'learned', limit: 10, approvedOnly: false,
    });
    const routedList = await databaseModule.listKnowledgeRecords({
      source: 'learned', offset: 0, limit: 10,
    });
    const routedCount = await databaseModule.countKnowledgeRecords('learned');
    const routedVersions = await databaseModule.getKnowledgeVersions(
      'parity-record', { source: 'learned' }
    );
    const routedVersionPage = await databaseModule.getKnowledgeVersionPage({ limit: 10 });
    const routedReviews = await databaseModule.getKnowledgeReviewProposals({ status: 'pending_review' });
    const routedReviewPage = await databaseModule.getKnowledgeReviewPage({ limit: 10 });
    const routedCandidates = await databaseModule.searchKnowledgeCandidates(
      'Generation API parity record?', { maxCandidates: 20 }
    );
    const routedHybrid = await databaseModule.searchKnowledgeHybridCandidates(
      'Generation API parity record?', { maxCandidates: 20 }
    );
    if (routedByIds.length !== 1 || routedByIds[0].id !== 'parity-record' ||
      !routedPage.records.some((record) => record.id === 'parity-record') ||
      !routedList.records.some((record) => record.id === 'parity-record') ||
      routedCount < 1 || routedVersions.length < 1 || routedVersionPage.records.length < 1 ||
      !routedReviews.some((proposal) => proposal.recordId === 'parity-record') ||
      !routedReviewPage.records.some((proposal) => proposal.recordId === 'parity-record') ||
      !routedCandidates.some((record) => record.id === 'parity-record') ||
      !routedHybrid.some((record) => record.id === 'parity-record')) {
      throw new Error('A public database read/search API diverged after generation cutover.');
    }

    await databaseModule.putKnowledgeRecord({
      id: 'parity-record',
      question: 'Generation API parity record?',
      answer: 'Updated through the public routed API.',
      status: 'approved',
    }, { source: 'learned' });
    const mutationProposal = await databaseModule.createKnowledgeReviewProposal({
      recordId: 'parity-record',
      source: 'learned',
      proposedRecord: {
        id: 'parity-record',
        question: 'Generation API parity record?',
        answer: 'A proposal created through the routed API.',
        status: 'approved',
      },
      similarity: 0.88,
    });
    const mutationResolution = await databaseModule.resolveKnowledgeReviewProposal(
      mutationProposal.proposalId,
      'reject',
    );
    if (mutationResolution?.status !== 'rejected') {
      throw new Error('Public review rejection did not preserve its legacy API result.');
    }

    const acceptedProposal = await databaseModule.createKnowledgeReviewProposal({
      recordId: 'parity-record',
      source: 'learned',
      proposedRecord: {
        id: 'parity-record',
        question: 'Generation API parity record?',
        answer: 'Accepted through the generation API.',
        status: 'approved',
      },
      similarity: 0.93,
    });
    const acceptedResolution = await databaseModule.resolveKnowledgeReviewProposal(
      acceptedProposal.proposalId,
      'accept',
    );
    if (acceptedResolution?.status !== 'accepted' ||
      acceptedResolution.record?.answer !== 'Accepted through the generation API.') {
      throw new Error('Generation review acceptance did not preserve the legacy API result.');
    }

    const staleProposal = await databaseModule.createKnowledgeReviewProposal({
      recordId: 'parity-record',
      source: 'learned',
      proposedRecord: {
        id: 'parity-record',
        question: 'Generation API parity record?',
        answer: 'This stale proposal must not overwrite newer user data.',
        status: 'approved',
      },
      similarity: 0.9,
    });
    await databaseModule.putKnowledgeRecord({
      id: 'parity-record',
      question: 'Generation API parity record?',
      answer: 'Newer user-authored value wins.',
      status: 'approved',
    }, { source: 'learned' });
    const staleResolution = await databaseModule.resolveKnowledgeReviewProposal(
      staleProposal.proposalId,
      'accept',
    );
    const afterStaleResolution = (await databaseModule.getKnowledgeRecordsByIds(
      ['parity-record'], { source: 'learned' }
    ))[0];
    if (staleResolution?.status !== 'stale' ||
      afterStaleResolution?.answer !== 'Newer user-authored value wins.') {
      throw new Error('Stale review acceptance overwrote a newer user-authored record.');
    }

    await databaseModule.setKnowledgeMetadata('generation-parity-user-metadata', {
      owner: 'acceptance-test',
      revision: 7,
    });
    const metadataRoundTrip = await databaseModule.getKnowledgeMetadata('generation-parity-user-metadata');
    if (JSON.stringify(metadataRoundTrip) !== JSON.stringify({
      owner: 'acceptance-test',
      revision: 7,
    })) {
      throw new Error('Generation cutover changed public metadata semantics.');
    }

    await databaseModule.clearPretrainedEmbeddingIndex({ batchSize: 2 });

    await databaseModule.putKnowledgeRecord({
      id: 'routed-custom-old',
      question: 'Old custom source record?',
      answer: 'This record must be removed by source replacement.',
      status: 'approved',
    }, { source: 'custom' });
    await databaseModule.replaceKnowledgeSource('custom', [{
      id: 'routed-custom',
      question: 'Routed custom source replacement?',
      answer: 'Source replacement must be scoped.',
      status: 'approved',
    }]);
    const oldCustomAfterReplace = await databaseModule.getKnowledgeRecordsByIds(
      ['routed-custom-old'], { source: 'custom' }
    );
    if (oldCustomAfterReplace.length) {
      throw new Error('Source replacement did not remove the prior source record.');
    }
    await databaseModule.replaceKnowledgePack('unrelated-parity-pack', [{
      id: 'unrelated-pack-record',
      question: 'Unrelated pack must remain?',
      answer: 'Replacing another pack must not remove this record.',
      status: 'approved',
    }]);
    await databaseModule.replaceKnowledgePack('routed-parity-pack', [{
      id: 'routed-pack-record',
      question: 'Routed pack replacement?',
      answer: 'Pack replacement must be scoped.',
      status: 'approved',
    }]);
    const routedPack = await databaseModule.searchKnowledgeCandidates(
      'Routed pack replacement?', { source: 'pack', maxCandidates: 20 }
    );
    if (!routedPack.some((record) => record.id === 'routed-parity-pack:routed-pack-record')) {
      throw new Error('Public pack replacement/search did not route to the active generation.');
    }
    await databaseModule.removeKnowledgePack('routed-parity-pack');
    const unrelatedPack = await databaseModule.searchKnowledgeCandidates(
      'Unrelated pack must remain?', { source: 'pack', maxCandidates: 20 }
    );
    if (!unrelatedPack.some((record) => record.id === 'unrelated-parity-pack:unrelated-pack-record')) {
      throw new Error('Removing one pack changed an unrelated pack.');
    }
    await databaseModule.deleteKnowledgeRecord('routed-custom', { source: 'custom' });
    const parityAfterPublicMutations = await databaseModule.verifyShadowParity({
      sampleQuery: 'Generation API parity record?',
      pageSize: 2,
    });
    if (!parityAfterPublicMutations.inSync) {
      throw new Error('Public API mutation parity failed: ' + parityAfterPublicMutations.diffs.join('; '));
    }

    const backupReader = streamModule.createKnowledgeBackupStream({ chunkSize: 2 }).getReader();
    const backupParts = [];
    while (true) {
      const { value, done } = await backupReader.read();
      if (done) break;
      backupParts.push(value);
    }
    const backupBlob = new Blob(backupParts, { type: 'application/x-ndjson' });
    const validStage = await streamModule.stageKnowledgeRestore(backupBlob, { batchSize: 2 });
    // A second real browser tab acknowledges a write after staging but before
    // activation. Because learned is not a selected restore source, that write
    // must be carried into the new generation rather than being lost.
    const concurrentWriteAcknowledged = await globalThis.writeConcurrentKnowledgeDuringRestore();
    if (!concurrentWriteAcknowledged) {
      throw new Error('The concurrent browser tab did not acknowledge its write.');
    }
    const generationRestore = await streamModule.commitStagedKnowledgeRestore(validStage.restoreId, {
      strategy: 'auto',
      replaceSources: ['custom'],
    });
    if (!generationRestore.committed || !generationRestore.generationId) {
      throw new Error('Staged streaming restore did not atomically activate its generation.');
    }
    const concurrentRecord = (await databaseModule.getKnowledgeRecordsByIds(
      ['concurrent-tab-learned'], { source: 'learned' }
    ))[0];
    if (concurrentRecord?.answer !== 'This acknowledged write must survive the restore.') {
      throw new Error('A concurrent acknowledged write was lost during staged restore activation.');
    }
    const parityAfterRestore = await databaseModule.verifyShadowParity({
      sampleQuery: 'Generation API parity record?',
      pageSize: 2,
    });
    if (!parityAfterRestore.inSync) {
      throw new Error('Generation API parity failed after restore: ' + parityAfterRestore.diffs.join('; '));
    }

    // Corrupt chunk data must be rejected before activation and leave no staged rows.
    const backupText = await backupBlob.text();
    const parsedChunk = backupText.split('\n').find((line) => line.includes('"type":"chunk"'));
    if (!parsedChunk) throw new Error('Generated streaming backup did not contain a chunk.');
    const corruptText = backupText.replace(parsedChunk, parsedChunk.replace(/"checksum":"[a-f0-9]{64}"/, '"checksum":"' + '0'.repeat(64) + '"'));
    let corruptRejected = false;
    try {
      await streamModule.stageKnowledgeRestore(new Blob([corruptText]), { batchSize: 2 });
    } catch {
      corruptRejected = true;
    }
    if (!corruptRejected) throw new Error('Corrupted streaming backup was accepted.');

    // Simulate quota exhaustion at the staging boundary. The partially received
    // restore must be discarded and the active generation must remain unchanged.
    const originalAdd = globalThis.IDBObjectStore.prototype.add;
    let quotaInjected = false;
    globalThis.IDBObjectStore.prototype.add = function (...args) {
      if (this.name === databaseModule.KNOWLEDGE_RESTORE_STAGING_STORE && !quotaInjected) {
        quotaInjected = true;
        throw new DOMException('Synthetic IndexedDB quota exhaustion.', 'QuotaExceededError');
      }
      return originalAdd.apply(this, args);
    };
    let quotaRejected = false;
    try {
      await streamModule.stageKnowledgeRestore(backupBlob, { batchSize: 1 });
    } catch (error) {
      quotaRejected = error?.name === 'QuotaExceededError';
    } finally {
      globalThis.IDBObjectStore.prototype.add = originalAdd;
    }
    if (!quotaInjected || !quotaRejected) {
      throw new Error('Quota exhaustion was not surfaced by streaming restore staging.');
    }

    const afterCorruptTx = upgradedDatabase.transaction(databaseModule.KNOWLEDGE_RESTORE_STAGING_STORE, 'readonly');
    const afterCorruptDone = databaseModule.transactionResult(afterCorruptTx);
    const stagedAfterCorrupt = await databaseModule.requestResult(
      afterCorruptTx.objectStore(databaseModule.KNOWLEDGE_RESTORE_STAGING_STORE).count()
    );
    await afterCorruptDone;
    if (stagedAfterCorrupt !== 0) throw new Error('Corrupted backup left orphaned staging records.');

    // Simulate a tab being closed after the receiving marker and one staging batch
    // are committed. Startup recovery must discard the abandoned restore safely.
    const abandonedId = 'restore-abandoned-native-tab';
    const abandonedTx = upgradedDatabase.transaction([
      databaseModule.KNOWLEDGE_METADATA_STORE,
      databaseModule.KNOWLEDGE_RESTORE_STAGING_STORE,
    ], 'readwrite');
    const abandonedDone = databaseModule.transactionResult(abandonedTx);
    abandonedTx.objectStore(databaseModule.KNOWLEDGE_METADATA_STORE).put({
      key: 'restore:' + abandonedId,
      value: { restoreId: abandonedId, state: 'receiving', startedAt: '2000-01-01T00:00:00.000Z' },
      updatedAt: '2000-01-01T00:00:00.000Z',
    });
    abandonedTx.objectStore(databaseModule.KNOWLEDGE_RESTORE_STAGING_STORE).put({
      restoreId: abandonedId,
      source: 'learned',
      id: 'partial-record',
      index: 0,
      record: { id: 'partial-record', source: 'learned', question: 'Partial?', answer: 'No.' },
    });
    await abandonedDone;
    await streamModule.cleanupIncompleteKnowledgeRestores({ olderThanMs: 0 });
    const abandonedStatus = await streamModule.getKnowledgeRestoreStatus(abandonedId);
    const abandonedRead = upgradedDatabase.transaction(databaseModule.KNOWLEDGE_RESTORE_STAGING_STORE, 'readonly');
    const abandonedReadDone = databaseModule.transactionResult(abandonedRead);
    const abandonedRows = await databaseModule.requestResult(
      abandonedRead.objectStore(databaseModule.KNOWLEDGE_RESTORE_STAGING_STORE).index('restoreId')
        .count(globalThis.IDBKeyRange.only(abandonedId))
    );
    await abandonedReadDone;
    if (abandonedStatus || abandonedRows !== 0) {
      throw new Error('Startup recovery did not clean an abandoned mid-restore session.');
    }

    await databaseModule.deleteKnowledgeDatabase();
    return {
      indexedDBFactory: Object.prototype.toString.call(globalThis.indexedDB),
      generationAdapterVerified: true,
      generationWriteBarrierVerified: true,
      upgradedVersion: upgradedDatabase.version,
      legacyRecordPreserved: true,
      nativeWriteBarrierVerified: true,
      nativeRevisionTrackingVerified: true,
      staleEmbeddingMergeRejected: true,
      reservedMetadataKeysProtected: true,
      fullRestoreCommitted: true,
      abortedCommitRolledBack: true,
      generationCutoverIntegrityVerified: true,
      fullRecordHistoryReviewParityBeforeAndAfterRestore: true,
      publicDatabaseApiParityVerified: true,
      streamingGenerationRestoreCommitted: true,
      corruptedBackupRejectedAndStagingCleaned: true,
      quotaFailureSurfaced: true,
      abandonedRestoreRecovered: true,
      twoTabAcknowledgedWritePreserved: true,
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

const mode = process.argv[2] || '--browser';
const runners = {
  '--browser': runBrowserKnowledgeBenchmark,
  '--test-embedding': runPretrainedEmbeddingBrowserTest,
  '--test-indexeddb': runBrowserIndexedDBTest,
};
const runner = runners[mode];
if (!runner) throw new Error(`Unknown benchmark mode: ${mode}`);
await runner();
