import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { mkdtemp, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { chromium, type Browser, type BrowserContext } from 'playwright';

type JsonValue =
  | string
  | number
  | boolean
  | null
  | JsonValue[]
  | { [key: string]: JsonValue };

interface WaitForServerOptions {
  exitMessage: string;
  timeoutMessage: string;
  attempts?: number;
  intervalMs?: number;
}

interface BenchmarkTimingsMs {
  writeBatched: number;
  count: number;
  firstPage: number;
  randomRead100: number;
  flatIndexBuild: number;
  lexicalSearch: number;
  offlineVectorSearch: number;
  hybridSearch: number;
  flatIncrementalSync: number;
  compact: number;
}

interface LatencyPercentiles {
  samples: number;
  p50: number;
  p95: number;
  p99: number;
}

interface BackupBenchmarkReport {
  exportMs: number;
  exportBytes: number;
  stageMs: number;
  commitMs: number;
  restoreMs: number;
  restoreVerificationMs: number;
  restoredRecords: number;
  restoredKnowledgeCount: number;
  restoredSampleRecords: number;
  restoredSampleIntegrity: boolean;
  rootChecksum: string;
}

interface DemfStatsReport {
  format: string;
  version: number;
  dimensions: number;
  activeRecords: number;
  slotCount: number;
  slotCapacity: number;
  metaTableBytes: number;
  utf8BlobBytes: number;
  utf8UsedBytes: number;
  vectorMatrixBytes: number;
  totalBufferBytes: number;
  wasmLinearMemoryBytes: number;
  vectorRetrievalBackend: string | null;
  incrementalSyncVerified: boolean;
}

interface BrowserKnowledgeBenchmarkResult {
  benchmark: string;
  syntheticDataOnly: boolean;
  datasetProfile: string;
  embeddingEngine: string;
  embeddingProbe: { dimensions: number; l2Norm: number };
  benchmarkDurationMs: number;
  userAgent: string;
  recordsRequested: number;
  recordsWritten: number;
  recordsCounted: number;
  completed: boolean;
  writeError: { name: string; message: string } | null;
  persistedStorageGranted: boolean;
  firstPageRecords: number;
  randomReadRecords: number;
  searchCandidates: number;
  timingsMs: BenchmarkTimingsMs;
  queryLatencyMs: { vector: LatencyPercentiles; hybrid: LatencyPercentiles };
  demfV2: DemfStatsReport;
  retrievalResults: { lexical: number; vector: number; hybrid: number };
  backup: BackupBenchmarkReport | null;
  recordsPerSecond: number;
  memory: {
    beforeBytes: number | null;
    afterBytes: number | null;
    userAgentSpecific: unknown;
    note: string;
  };
  storage: {
    before: StorageEstimate | null;
    after: StorageEstimate | null;
    defaultQuotaBeforeOverride: JsonValue;
    quotaOverrideBytes: number;
  };
  completedAt: string;
  nodeProcessMemory?: NodeJS.MemoryUsage;
}

interface BenchmarkRunRecord {
  index: number;
  label: string;
  filename: string;
  report: BrowserKnowledgeBenchmarkResult;
}

interface SeriesMetricSummary {
  samples: number[];
  median: number;
  p95: number;
  min: number;
  max: number;
}

function resolveChromiumExecutablePath(): string | undefined {
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    return process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  }
  const defaultExecutable = chromium.executablePath();
  if (existsSync(defaultExecutable)) return defaultExecutable;
  const legacyFallback = '/ms-playwright/chrome-headless-shell-linux64/chrome-headless-shell';
  if (existsSync(legacyFallback)) return legacyFallback;
  if (existsSync('/ms-playwright')) {
    const entries = readdirSync('/ms-playwright')
      .filter((name) => name.startsWith('chromium_headless_shell-'))
      .sort()
      .reverse();
    for (const entry of entries) {
      const candidate = join(
        '/ms-playwright',
        entry,
        'chrome-headless-shell-linux64',
        'chrome-headless-shell',
      );
      if (existsSync(candidate)) return candidate;
    }
  }
  return undefined;
}

export function startViteServer(port: number): ChildProcess {
  return spawn(
    process.execPath,
    [
      'node_modules/vite/bin/vite.js',
      '--host',
      '127.0.0.1',
      '--port',
      String(port),
      '--strictPort',
      '--bypass-lock',
    ],
    {
      stdio: 'inherit',
      env: {
        ...process.env,
        DISABLE_HMR: 'true',
        GITHUB_ACTIONS: 'false',
        GITHUB_REPOSITORY: '',
      },
    },
  );
}

async function stopServer(child: ChildProcess | undefined): Promise<void> {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;

  const exited = new Promise<void>((resolve) => {
    child.once('exit', () => resolve());
  });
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

export async function closeBrowserTest(
  browser: Browser | BrowserContext | undefined,
  server: ChildProcess | undefined,
): Promise<void> {
  try {
    await browser?.close();
  } finally {
    await stopServer(server);
  }
}

export async function waitForServer(
  child: ChildProcess,
  url: string,
  {
    exitMessage,
    timeoutMessage,
    attempts = 120,
    intervalMs = 500,
  }: WaitForServerOptions,
): Promise<void> {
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

function formatError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function readBenchmarkRecordCount(): number {
  const args = process.argv.slice(2);
  const recordsFlagIndex = args.findIndex(
    (argument) => argument === '--records' || argument.startsWith('--records='),
  );
  const recordsFlag = recordsFlagIndex >= 0 ? args[recordsFlagIndex] : undefined;
  const cliNextValue = recordsFlagIndex >= 0 ? args[recordsFlagIndex + 1] : undefined;
  if (recordsFlag === '--records' && cliNextValue === undefined) {
    throw new RangeError('--records requires a positive safe integer.');
  }
  const cliValue = recordsFlag === undefined
    ? undefined
    : recordsFlag === '--records'
      ? cliNextValue
      : recordsFlag.slice('--records='.length);
  const rawValue = cliValue ?? process.env.DEMI_BENCHMARK_RECORDS ?? '10000';
  const records = Number(rawValue);
  if (!Number.isSafeInteger(records) || records < 1) {
    throw new RangeError('--records / DEMI_BENCHMARK_RECORDS must be a positive safe integer.');
  }
  if (records > 1_000_000) {
    throw new RangeError('--records is capped at 1,000,000.');
  }
  return records;
}

const benchmarkRecordCount = readBenchmarkRecordCount();

async function runBrowserKnowledgeBenchmark(): Promise<void> {
  const benchmarkStartedAt = performance.now();
  const total = benchmarkRecordCount;
  const benchmarkBackup = process.env.DEMI_BENCHMARK_BACKUP === '1';
  const port = Number.parseInt(process.env.DEMI_BENCHMARK_PORT || '4174', 10);
  const url = `http://127.0.0.1:${port}`;

  const server = startViteServer(port);
  const profileDir = await mkdtemp(join(tmpdir(), 'demi-bench-profile-'));
  let browser: BrowserContext | undefined;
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
    const pageErrors: string[] = [];
    page.setDefaultTimeout(30 * 60 * 1000);
    page.on('console', (message) => process.stdout.write(`[browser] ${message.text()}\n`));
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.goto(`${url}/benchmark.html`, { waitUntil: 'domcontentloaded' });
    const cdp = await page.context().newCDPSession(page);
    let defaultQuota: JsonValue = null;
    try {
      const quotaResult = await cdp.send('Storage.getUsageAndQuota', { origin: url });
      defaultQuota = quotaResult as unknown as JsonValue;
      await cdp.send('Storage.overrideQuotaForOrigin', {
        origin: url,
        quotaSize: 16 * 1024 * 1024 * 1024,
      });
    } catch (error) {
      process.stderr.write(`Could not override Chromium origin quota: ${formatError(error)}\n`);
    }
    const moduleResponse = await page.request.get(`${url}/src/infrastructure/knowledgeStore.ts`);
    if (!moduleResponse.ok()) {
      throw new Error(
        `Vite module response ${moduleResponse.status()}: ${(await moduleResponse.text()).slice(0, 4000)}`,
      );
    }

    const browserEvalSource = `
      (async ({ total, defaultQuota, benchmarkBackup }) => {
        const wasmBindings = await import('/src/bindings/demiWasm.ts');
        const wasm = await wasmBindings.loadDemiWasm();
        if (!wasm?.DemiFlatIndex || !wasm.embed_text_offline) {
          throw new Error('Benchmark requires Rust DEMF v2 and embed_text_offline WASM exports.');
        }
        const embeddingProbeVector = wasm.embed_text_offline('DEMF benchmark L2 probe', 128);
        const embeddingProbeNorm = Math.hypot(...embeddingProbeVector);
        if (Math.abs(embeddingProbeNorm - 1) > 1e-4) {
          throw new Error('Rust embed_text_offline returned a non-normalized L2 vector.');
        }
        const workerClients = await import('/src/infrastructure/workers/workerClients.ts');
        const searchClient = workerClients.createKnowledgeSearchClient();
        const db = await import('/src/infrastructure/knowledgeStore.ts');
        try {
          await db.deleteKnowledgeDatabase();
          const memory = () => performance.memory?.usedJSHeapSize ?? null;
          const memoryBefore = memory();
          const persisted = (await navigator.storage?.persist?.().catch(() => false)) ?? false;
          const quotaBefore = await navigator.storage?.estimate?.();
          const start = performance.now();
          let written = 0;
          let writeError = null;
          const ingestBatchSize = Math.max(db.SQLITE_BULK_LOAD_THRESHOLD, 2000);
          const transactionBatchSize = 1000;

          const makeBenchmarkRecord = (id) => ({
            id: 'browser-bench-' + String(id).padStart(8, '0'),
            question: 'record ' + id,
            answer: 'answer ' + id,
            updatedAt: '2026-01-01T00:00:00.000Z',
          });

          for (let offset = 0; offset < total; offset += ingestBatchSize) {
            const size = Math.min(ingestBatchSize, total - offset);
            const records = Array.from({ length: size }, (_, index) =>
              makeBenchmarkRecord(offset + index)
            );
            try {
              await db.putKnowledgeRecords(records, {
                source: 'learned',
                batchSize: transactionBatchSize,
              });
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
            'browser-bench-' + String((index * 7919) % Math.max(1, count)).padStart(8, '0')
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

          const percentile = (samples, fraction) => {
            const sorted = [...samples].sort((left, right) => left - right);
            return Number((sorted[Math.max(0, Math.ceil(sorted.length * fraction) - 1)] ?? 0).toFixed(2));
          };
          const sampleLatency = async (search, sampleCount) => {
            const samples = [];
            for (let index = 0; index < sampleCount; index += 1) {
              const sampleStart = performance.now();
              await search();
              samples.push(performance.now() - sampleStart);
            }
            return {
              samples: sampleCount,
              p50: percentile(samples, 0.50),
              p95: percentile(samples, 0.95),
              p99: percentile(samples, 0.99),
            };
          };
          const querySampleCount = total >= 100000 ? 8 : 20;
          const vectorLatency = await sampleLatency(
            () => db.searchKnowledgeVectors(query, { limit: 20 }),
            querySampleCount,
          );
          const hybridLatency = await sampleLatency(
            () => db.searchKnowledgeHybridCandidates(query, { maxCandidates: 100 }),
            querySampleCount,
          );
          const compactStats = await searchClient.compactFlatIndex();
          const compactMs = compactStats?.compactMs ?? 0;
          if (compactStats?.activeRecords !== count) {
            throw new Error('DEMF compact changed the active record count.');
          }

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
            source: 'learned', limit: 5, minScore: 0.05,
          });
          await db.putKnowledgeRecord({
            id: probeId,
            question: probeQuestion,
            answer: 'edited probe answer',
            status: 'approved',
          }, { source: 'learned' });
          const afterEditVector = await db.searchKnowledgeVectors(probeQuestion, {
            source: 'learned', limit: 5, minScore: 0.05,
          });
          await db.deleteKnowledgeRecord(probeId, { source: 'learned' });
          const afterDeleteStats = await searchClient.getFlatIndexStats();
          const afterDeleteVector = await db.searchKnowledgeVectors(probeQuestion, {
            source: 'learned', limit: 5, minScore: 0.05,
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
            const exportStart = performance.now();
            const reader = db.createKnowledgeBackupStream().getReader();
            let bytes = 0;
            while (true) {
              const { value, done } = await reader.read();
              if (done) break;
              bytes += value.byteLength;
            }
            const exportMs = performance.now() - exportStart;

            const restoreStart = performance.now();
            const stageStart = performance.now();
            const backupBytes = await new Response(db.createKnowledgeBackupStream()).arrayBuffer();
            const backupFile = new File([backupBytes], 'demi-backup.ndjson', {
              type: 'application/x-ndjson',
            });
            const staged = await db.stageKnowledgeRestore(backupFile, { batchSize: 1000 });
            const stageMs = performance.now() - stageStart;
            const commitStart = performance.now();
            await db.commitStagedKnowledgeRestore(staged.restoreId);
            const commitMs = performance.now() - commitStart;
            const restoreMs = performance.now() - restoreStart;
            const verifyStart = performance.now();
            const restoredKnowledgeCount = await db.countKnowledgeRecords('learned');
            const sampleIds = Array.from({ length: Math.min(100, total) }, (_, index) => ({
              id: index,
              key: 'browser-bench-' + String(index).padStart(8, '0'),
            }));
            const restoredSamples = await db.getKnowledgeRecordsByIds(
              sampleIds.map((sample) => sample.key),
              { source: 'learned' },
            );
            const restoredSampleIntegrity = restoredSamples.length === sampleIds.length &&
              restoredSamples.every((record, index) => {
                const id = sampleIds[index].id;
                return record.id === 'browser-bench-' + String(id).padStart(8, '0') &&
                  record.question === 'record ' + id &&
                  record.answer === 'answer ' + id;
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
            embeddingEngine: 'Rust embed_text_offline (128D L2-normalized); ONNX inference disabled',
            embeddingProbe: {
              dimensions: embeddingProbeVector.length,
              l2Norm: embeddingProbeNorm,
            },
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
              compact: Number(compactMs.toFixed(2)),
            },
            queryLatencyMs: {
              vector: vectorLatency,
              hybrid: hybridLatency,
            },
            demfV2: {
              format: compactStats?.format ?? demfStats?.format ?? 'DEMF',
              version: compactStats?.version ?? demfStats?.version ?? 2,
              dimensions: compactStats?.dimensions ?? demfStats?.dimensions ?? 128,
              activeRecords: compactStats?.activeRecords ?? demfStats?.activeRecords ?? 0,
              slotCount: compactStats?.slotCount ?? demfStats?.slotCount ?? 0,
              slotCapacity: compactStats?.slotCapacity ?? demfStats?.slotCapacity ?? 0,
              metaTableBytes: compactStats?.metaTableBytes ?? demfStats?.metaTableBytes ?? 0,
              utf8BlobBytes: compactStats?.utf8BlobBytes ?? demfStats?.utf8BlobBytes ?? 0,
              utf8UsedBytes: compactStats?.utf8UsedBytes ?? demfStats?.utf8UsedBytes ?? 0,
              vectorMatrixBytes: compactStats?.vectorMatrixBytes ?? demfStats?.vectorMatrixBytes ?? 0,
              totalBufferBytes: compactStats?.totalBufferBytes ?? demfStats?.totalBufferBytes ?? 0,
              wasmLinearMemoryBytes: compactStats?.wasmLinearMemoryBytes ?? 0,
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
      })(${JSON.stringify({ total, defaultQuota, benchmarkBackup })})
    `;

    const result = (await page.evaluate(browserEvalSource)) as BrowserKnowledgeBenchmarkResult;
    if (pageErrors.length) throw new Error(`Browser page errors: ${pageErrors.join(' | ')}`);

    result.benchmarkDurationMs = Math.round(performance.now() - benchmarkStartedAt);
    result.nodeProcessMemory = process.memoryUsage();
    await writeFile('browser-knowledge-benchmark.json', JSON.stringify(result, null, 2));
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
    if (
      result.recordsCounted !== total ||
      result.recordsWritten !== total ||
      result.firstPageRecords !== Math.min(50, total) ||
      result.randomReadRecords !== Math.min(100, total) ||
      result.searchCandidates < 1 ||
      result.demfV2.version !== 2 ||
      result.demfV2.activeRecords !== total ||
      !result.demfV2.incrementalSyncVerified ||
      !Number.isFinite(result.demfV2.wasmLinearMemoryBytes) ||
      result.demfV2.wasmLinearMemoryBytes <= 0 ||
      result.embeddingEngine !== 'Rust embed_text_offline (128D L2-normalized); ONNX inference disabled' ||
      result.embeddingProbe.dimensions !== 128 ||
      !Number.isFinite(result.embeddingProbe.l2Norm) ||
      Math.abs(result.embeddingProbe.l2Norm - 1) > 1e-4 ||
      !Number.isFinite(result.timingsMs.compact) ||
      !Number.isFinite(result.queryLatencyMs.vector.p99) ||
      !Number.isFinite(result.queryLatencyMs.hybrid.p99) ||
      !Number.isFinite(result.benchmarkDurationMs) ||
      (total <= 10000 && result.benchmarkDurationMs > 120000) ||
      (benchmarkBackup && result.backup?.restoredKnowledgeCount !== total)
    ) {
      if (total <= 10000 && result.benchmarkDurationMs > 120000) {
        console.error(`${total}-record benchmark exceeded its 120-second budget (${result.benchmarkDurationMs} ms).`);
      }
      process.exitCode = 1;
    }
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

interface EmbeddingOnlineResult {
  installed: { ready: boolean; model: string; dtype: string; dimensions: number };
  dimensions: number[];
  relatedCosine: number;
  unrelatedCosine: number;
  vectorSearchIds: string[];
  vectorSearchScores: number[];
  rebuildBlockedByBarrier: boolean;
  storage: StorageEstimate | null;
  userAgent: string;
}

interface EmbeddingOfflineResult {
  available: boolean;
  dimensions: number[];
  vectorSearchIds: string[];
  vectorSearchScores: number[];
}

async function runPretrainedEmbeddingBrowserTest(): Promise<void> {
  const port = Number.parseInt(process.env.DEMI_MODEL_TEST_PORT || '4175', 10);
  const url = `http://127.0.0.1:${port}`;
  const server = startViteServer(port);
  let browser: Browser | undefined;
  try {
    await waitForServer(server, url, {
      exitMessage: 'Vite server exited before model test.',
      timeoutMessage: 'Timed out waiting for Vite model-test server.',
    });

    browser = await chromium.launch({
      headless: true,
      args: ['--enable-precise-memory-info', '--disable-dev-shm-usage', '--no-sandbox'],
    });
    const context = await browser.newContext();
    const page = await context.newPage();
    const pageErrors: string[] = [];
    page.setDefaultTimeout(30 * 60 * 1000);
    page.on('console', (message) => {
      if (/modelProgress|semanticCheck/.test(message.text())) {
        process.stdout.write(`[browser] ${message.text()}\n`);
      }
    });
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.goto(`${url}/benchmark.html`, { waitUntil: 'domcontentloaded' });

    const online = (await page.evaluate(`
      (async () => {
        await import('/src/infrastructure/workers/workerClients.ts');
        const model = await import('/src/engines/engines.ts');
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
        const database = await import('/src/infrastructure/knowledgeStore.ts');
        await database.deleteKnowledgeDatabase();
        await database.setKnowledgeMetadata('pretrained-embedding-v1', {
          ready: true,
          model: installed.model,
          dtype: installed.dtype,
          dimensions: installed.dimensions,
        });
        await database.putKnowledgeRecords([
          { id: 'recursion-english', question: 'How does a recursive function work?', answer: texts[0], status: 'approved' },
          { id: 'recursion-vietnamese', question: 'Hàm đệ quy hoạt động như thế nào?', answer: texts[1], status: 'approved' },
          { id: 'tree-care', question: 'Cách chăm sóc cây xanh', answer: texts[2], status: 'approved' },
        ], { source: 'learned' });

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
          source: 'learned', limit: 5, candidateLimit: 100, minScore: -1,
        });
        const cosine = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
        const relatedCosine = cosine(vectors[0], vectors[1]);
        const unrelatedCosine = cosine(vectors[0], vectors[2]);
        console.log(JSON.stringify({ semanticCheck: { relatedCosine, unrelatedCosine } }));
        return {
          installed,
          dimensions: vectors.map((vector) => vector.length),
          relatedCosine,
          unrelatedCosine,
          vectorSearchIds: vectorResults.map((item) => item.record.id),
          vectorSearchScores: vectorResults.map((item) => item.score),
          rebuildBlockedByBarrier,
          storage: (await navigator.storage?.estimate?.()) ?? null,
          userAgent: navigator.userAgent,
        };
      })()
    `)) as EmbeddingOnlineResult;

    if (pageErrors.length) throw new Error(`Browser page errors: ${pageErrors.join(' | ')}`);
    assert.equal(online.installed.ready, true);
    assert.equal(
      online.rebuildBlockedByBarrier,
      true,
      'Pretrained embedding rebuild must use the legacy write barrier.',
    );
    assert.deepEqual(online.dimensions, [384, 384, 384]);
    assert.ok(Number.isFinite(online.relatedCosine) && Number.isFinite(online.unrelatedCosine));
    assert.ok(
      online.relatedCosine > online.unrelatedCosine,
      'Related English and Vietnamese explanations should rank above unrelated text',
    );
    assert.equal(
      online.vectorSearchIds[0],
      'recursion-english',
      'Indexed pretrained vector search should rank the matching concept first',
    );

    await context.route('**/*', async (route) => {
      const requestUrl = route.request().url();
      if (
        requestUrl.startsWith(url) ||
        requestUrl.startsWith('data:') ||
        requestUrl.startsWith('blob:')
      ) {
        await route.continue();
      } else {
        await route.abort('internetdisconnected');
      }
    });
    await page.reload({ waitUntil: 'domcontentloaded' });

    const offline = (await page.evaluate(`
      (async () => {
        await import('/src/infrastructure/workers/workerClients.ts');
        const model = await import('/src/engines/engines.ts');
        const vectors = await model.embedTextsPretrained([
          'Hàm đệ quy tự gọi lại để giải quyết bài toán nhỏ hơn.',
          'A separate cached-model verification sentence.',
        ]);
        const database = await import('/src/infrastructure/knowledgeStore.ts');
        const vectorResults = await database.searchPretrainedKnowledgeVectors(
          'A recursive function calls itself with a smaller input until it reaches a base case.',
          { source: 'learned', limit: 5, candidateLimit: 100, minScore: -1 },
        );
        return {
          available: Array.isArray(vectors),
          dimensions: vectors?.map((vector) => vector.length) ?? [],
          vectorSearchIds: vectorResults.map((item) => item.record.id),
          vectorSearchScores: vectorResults.map((item) => item.score),
        };
      })()
    `)) as EmbeddingOfflineResult;

    if (pageErrors.length) throw new Error(`Browser page errors: ${pageErrors.join(' | ')}`);
    assert.equal(
      offline.available,
      true,
      'Cached model must load with all external network requests blocked',
    );
    assert.deepEqual(offline.dimensions, [384, 384]);
    assert.equal(
      offline.vectorSearchIds[0],
      'recursion-english',
      'Pretrained vector search must still work with all external requests blocked',
    );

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
    await writeFile('pretrained-embedding-browser-test.json', JSON.stringify(report, null, 2));
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  } finally {
    await closeBrowserTest(browser, server);
  }
}

async function runBrowserStorageTest(): Promise<void> {
  const port = Number.parseInt(process.env.DEMI_STORAGE_TEST_PORT || '4176', 10);
  const url = `http://127.0.0.1:${port}`;
  const server = startViteServer(port);
  let browser: Browser | undefined;
  try {
    await waitForServer(server, url, {
      exitMessage: 'Vite server exited before storage browser test.',
      timeoutMessage: 'Timed out waiting for storage browser test server.',
    });

    const executablePath = resolveChromiumExecutablePath();
    browser = await chromium.launch({
      headless: true,
      ...(executablePath ? { executablePath } : {}),
      args: ['--disable-dev-shm-usage', '--no-sandbox'],
    });
    const context = await browser.newContext();
    const page = await context.newPage();
    const pageErrors: string[] = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.goto(`${url}/benchmark.html`, { waitUntil: 'domcontentloaded' });

    const result = (await page.evaluate(`
      (async () => {
        await import('/src/infrastructure/workers/workerClients.ts');
        const db = await import('/src/infrastructure/knowledgeStore.ts');
        const storageModule = await import('/src/utils/coreUtils.ts');

        await db.deleteKnowledgeDatabase();
        await db.openKnowledgeDatabase();

        const freshStatus = await db.getGenerationCutoverStatus({ verifyChecksum: true });
        if (freshStatus.cutover?.mode !== 'generation' || !freshStatus.activeHealth?.ok) {
          throw new Error('Generation cutover status was not initialized cleanly on a fresh store.');
        }

        const barrierToken = await db.acquireKnowledgeWriteBarrier();
        let nativeWriterBlocked = false;
        try {
          try {
            await db.putKnowledgeRecord({
              id: 'native-barrier-blocked',
              question: 'Barrier should block this write?',
              answer: 'A held migration lease must reject the writer.',
            }, { source: 'learned' });
          } catch (error) {
            nativeWriterBlocked = /writes are paused/i.test(error?.message || '');
          }
        } finally {
          await db.releaseKnowledgeWriteBarrier(barrierToken);
        }
        if (!nativeWriterBlocked) {
          throw new Error('A knowledge write bypassed the durable migration barrier.');
        }

        await db.putKnowledgeRecord({
          id: 'native-post-barrier-write',
          question: 'Generation write resumes after barrier release?',
          answer: 'Generation writes must succeed cleanly after barrier release.',
        }, { source: 'learned' });
        const postBarrierMatches = await db.searchKnowledgeCandidates(
          'Generation write resumes after barrier release?',
        );
        if (!postBarrierMatches.some((record) => record.id === 'native-post-barrier-write')) {
          throw new Error('SQLite Generation write failed after barrier release.');
        }

        const embeddingSnapshotInput = {
          id: 'native-embedding-race',
          question: 'Embedding snapshot question?',
          answer: 'Original answer.',
          aliases: ['original alias'],
          keywords: ['original keyword'],
        };
        await db.putKnowledgeRecord(embeddingSnapshotInput, { source: 'learned' });
        const embeddingSnapshot = (await db.getKnowledgeRecordsByIds(
          [embeddingSnapshotInput.id],
          { source: 'learned' },
        ))[0];
        await db.putKnowledgeRecord({
          ...embeddingSnapshot,
          answer: 'Updated answer from another tab.',
        }, { source: 'learned' });
        const latestEmbeddingRecord = (await db.getKnowledgeRecordsByIds(
          [embeddingSnapshotInput.id],
          { source: 'learned' },
        ))[0];
        const staleEmbeddingMerge = db.mergePretrainedEmbeddingIntoCurrentRecord(
          latestEmbeddingRecord,
          embeddingSnapshot,
          { pretrainedEmbedding: new Int8Array([1, 2]), pretrainedVectorKeys: ['1:+'] },
        );
        if (staleEmbeddingMerge !== null ||
          latestEmbeddingRecord.answer !== 'Updated answer from another tab.') {
          throw new Error('Stale embedding snapshot overwrote a newer record.');
        }

        for (const reservedKey of [
          db.LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY,
          db.GENERATION_CUTOVER_KEY,
          'knowledge:active-generation',
        ]) {
          let rejected = false;
          try {
            await db.setKnowledgeMetadata(reservedKey, null);
          } catch (error) {
            rejected = /reserved for database lifecycle management/i.test(error?.message || '');
          }
          if (!rejected) throw new Error('Metadata setter accepted reserved key ' + reservedKey + '.');
        }

        const storage = globalThis.window.localStorage;
        storageModule.saveLearningSettings({ learningCount: 4 }, storage);
        storage.setItem(storageModule.LEARNED_KEY, JSON.stringify([{
          id: 'stale-mirror-entry',
          question: 'Stale mirror?',
          answer: 'Must be purged on restore.',
        }]));
        await db.putKnowledgeRecord({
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

        await db.restoreFullBackupData(makeBackup(11), bundledKnowledge, { storage });
        const restored = await db.searchKnowledgeCandidates('Restored native data?');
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
        await db.putKnowledgeRecord(rollbackRecord, { source: 'learned' });
        const beforeRollback = storage.getItem(storageModule.LEARNING_SETTINGS_KEY);
        await db.remoteKnowledgeStoreInvoke('sqliteArmStatementFailure', [{
          pattern: 'INSERT OR REPLACE INTO knowledge_records',
          times: 1,
          message: 'Injected restore commit failure.',
        }]);
        let restoreRejected = false;
        try {
          await db.restoreFullBackupData(makeBackup(99), bundledKnowledge, { storage });
        } catch {
          restoreRejected = true;
        } finally {
          await db.remoteKnowledgeStoreInvoke('sqliteDisarmStatementFailure', []);
        }
        if (!restoreRejected) {
          throw new Error('SQLite transaction abort did not reject the restore.');
        }
        if (storage.getItem(storageModule.LEARNING_SETTINGS_KEY) !== beforeRollback) {
          throw new Error('localStorage did not roll back after the transaction abort.');
        }
        const retained = await db.searchKnowledgeCandidates(rollbackRecord.question);
        if (!retained.some((record) => record.id === rollbackRecord.id)) {
          throw new Error('Transaction abort changed active SQLite data.');
        }

        const cutoverFirst = await db.enableGenerationCutover({ verifyChecksum: true });
        if (cutoverFirst.cutover?.mode !== 'generation' || !cutoverFirst.cutover?.activeGenerationId || !cutoverFirst.health?.ok) {
          throw new Error('Failed to activate native browser generation snapshot.');
        }
        const firstGenId = cutoverFirst.cutover.activeGenerationId;
        await db.putKnowledgeRecord({
          id: 'native-gen-parity-1',
          question: 'Native generation snapshot test?',
          answer: 'Generation mode stores and searches records cleanly.',
        }, { source: 'learned' });
        const cutoverSecond = await db.enableGenerationCutover({ verifyChecksum: true });
        if (cutoverSecond.cutover?.activeGenerationId === firstGenId || !cutoverSecond.health?.ok) {
          throw new Error('Second cutover did not create a distinct verified active generation.');
        }
        const rolledBack = await db.rollbackActiveGeneration(firstGenId);
        if (rolledBack.activeGenerationId !== firstGenId) {
          throw new Error('Browser generation rollback did not restore the target generation.');
        }

        await db.deleteKnowledgeDatabase();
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
      })()
    `)) as Record<string, boolean>;

    if (pageErrors.length) throw new Error(`Browser page errors: ${pageErrors.join(' | ')}`);
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  } finally {
    await closeBrowserTest(browser, server);
  }
}

const seriesRecords = benchmarkRecordCount;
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

async function removeReportIfPresent(filename: string): Promise<void> {
  await unlink(filename).catch((error: unknown) => {
    const code = typeof error === 'object' && error !== null && 'code' in error
      ? (error as { code?: unknown }).code
      : undefined;
    if (code !== 'ENOENT') throw error;
  });
}

async function clearPreviousSeriesReports(): Promise<void> {
  const reports = [
    'browser-knowledge-benchmark.json',
    'browser-knowledge-benchmark-series.json',
    ...Array.from({ length: seriesWarmups }, (_, index) =>
      `browser-knowledge-benchmark-warmup-${index + 1}.json`,
    ),
    ...Array.from({ length: 10 }, (_, index) =>
      `browser-knowledge-benchmark-sample-${index + 1}.json`,
    ),
  ];
  await Promise.all(reports.map(removeReportIfPresent));
}

async function runBrowserBenchmark(
  index: number,
  label: string,
  {
    backupRestore = seriesIncludeBackupRestore,
    recordCount = seriesRecords,
  }: { backupRestore?: boolean; recordCount?: number } = {},
): Promise<BenchmarkRunRecord> {
  await removeReportIfPresent('browser-knowledge-benchmark.json');

  return new Promise<BenchmarkRunRecord>((resolve, reject) => {
    const child = spawn(
      process.execPath,
      ['--experimental-strip-types', 'scripts/benchmark-knowledge.ts', '--browser'],
      {
        stdio: 'inherit',
        env: {
          ...process.env,
          DEMI_BENCHMARK_RECORDS: String(recordCount),
          DEMI_BENCHMARK_BACKUP: backupRestore ? '1' : '0',
        },
      },
    );

    child.once('error', reject);
    child.once('close', async (code, signal) => {
      if (code !== 0) {
        reject(new Error(`Browser benchmark ${label} failed (code=${code}, signal=${signal ?? 'none'}).`));
        return;
      }

      try {
        const raw = await readFile('browser-knowledge-benchmark.json', 'utf8');
        const report = JSON.parse(raw) as BrowserKnowledgeBenchmarkResult;
        if (
          report.recordsRequested !== recordCount ||
          report.recordsWritten !== recordCount ||
          report.recordsCounted !== recordCount ||
          report.completed !== true
        ) {
          throw new Error(`Benchmark ${label} did not complete the requested ${recordCount} records.`);
        }
        if (
          backupRestore &&
          (report.backup?.restoredKnowledgeCount !== recordCount ||
            report.backup?.restoredRecords !== recordCount ||
            report.backup?.restoredSampleIntegrity !== true ||
            report.backup?.restoredSampleRecords !== Math.min(100, recordCount) ||
            !/^[a-f0-9]{64}$/.test(report.backup?.rootChecksum || '') ||
            !Number.isFinite(report.backup?.exportBytes) ||
            report.backup.exportBytes <= 0 ||
            !Number.isFinite(report.backup?.restoreVerificationMs))
        ) {
          throw new Error(`Benchmark ${label} did not verify restored record counts, sample contents, and the backup checksum.`);
        }
        if (typeof report.userAgent !== 'string' || report.userAgent.length === 0) {
          throw new Error(`Benchmark ${label} is missing the Chromium user agent.`);
        }
        const requiredTimings: (keyof BenchmarkTimingsMs)[] = [
          'writeBatched',
          'count',
          'firstPage',
          'randomRead100',
          'flatIndexBuild',
          'lexicalSearch',
          'offlineVectorSearch',
          'hybridSearch',
          'flatIncrementalSync',
          'compact',
        ];
        for (const timing of requiredTimings) {
          if (!Number.isFinite(report.timingsMs?.[timing])) {
            throw new Error(`Benchmark ${label} is missing a valid ${timing} timing.`);
          }
        }
        if (
          report.demfV2?.version !== 2 ||
          report.demfV2?.activeRecords !== recordCount ||
          report.demfV2?.incrementalSyncVerified !== true ||
          !Number.isFinite(report.demfV2?.wasmLinearMemoryBytes) ||
          report.demfV2.wasmLinearMemoryBytes <= 0 ||
          report.embeddingProbe?.dimensions !== 128 ||
          Math.abs((report.embeddingProbe?.l2Norm ?? Number.NaN) - 1) > 1e-4 ||
          !Number.isFinite(report.queryLatencyMs?.vector?.p99) ||
          !Number.isFinite(report.queryLatencyMs?.hybrid?.p99) ||
          !Number.isFinite(report.benchmarkDurationMs) ||
          (recordCount <= 10000 && report.benchmarkDurationMs > 120000)
        ) {
          throw new Error(`Benchmark ${label} did not verify FlatKnowledgeIndexBuffer (DEMF v2) parity.`);
        }
        if (!Number.isFinite(report.recordsPerSecond) || report.recordsPerSecond <= 0) {
          throw new Error(`Benchmark ${label} is missing a valid recordsPerSecond value.`);
        }
        if (
          backupRestore &&
          (!Number.isFinite(report.backup?.exportMs) ||
            !Number.isFinite(report.backup?.stageMs) ||
            !Number.isFinite(report.backup?.commitMs) ||
            !Number.isFinite(report.backup?.restoreMs))
        ) {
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

function percentile(values: readonly number[], fraction: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(sorted.length * fraction) - 1)] ?? 0;
}

function summarize(
  samples: readonly BenchmarkRunRecord[],
  selector: (item: BenchmarkRunRecord) => number | null | undefined,
): SeriesMetricSummary | null {
  const values: number[] = [];
  for (const sample of samples) {
    const val = selector(sample);
    if (typeof val !== 'number' || !Number.isFinite(val)) return null;
    values.push(val);
  }
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const minimum = sorted.at(0);
  const maximum = sorted.at(-1);
  const medianValue = sorted.length % 2 ? sorted.at(middle) : undefined;
  const lowerMiddle = sorted.length % 2 === 0 ? sorted.at(middle - 1) : undefined;
  const upperMiddle = sorted.length % 2 === 0 ? sorted.at(middle) : undefined;
  if (
    minimum === undefined ||
    maximum === undefined ||
    (sorted.length % 2 === 0 && (lowerMiddle === undefined || upperMiddle === undefined)) ||
    (sorted.length % 2 === 1 && medianValue === undefined)
  ) {
    return null;
  }
  let median: number;
  if (medianValue !== undefined) {
    median = medianValue;
  } else if (lowerMiddle !== undefined && upperMiddle !== undefined) {
    median = (lowerMiddle + upperMiddle) / 2;
  } else {
    return null;
  }
  return {
    samples: values,
    median: Number(median.toFixed(2)),
    p95: Number(percentile(values, 0.95).toFixed(2)),
    min: Number(minimum.toFixed(2)),
    max: Number(maximum.toFixed(2)),
  };
}

async function runBrowserBenchmarkSeries(): Promise<void> {
  await clearPreviousSeriesReports();

  const completed: BenchmarkRunRecord[] = [];
  for (let index = 1; index <= seriesWarmups; index += 1) {
    const result = await runBrowserBenchmark(index, `warmup-${index}`, {
      backupRestore: false,
      recordCount: seriesWarmupRecords,
    });
    completed.push(result);
    process.stdout.write(`Completed warm-up ${index}/${seriesWarmups}.\n`);
  }

  const samples: BenchmarkRunRecord[] = [];
  for (let index = 1; index <= seriesRepetitions; index += 1) {
    const result = await runBrowserBenchmark(index, `sample-${index}`);
    samples.push(result);
    process.stdout.write(`Completed measured run ${index}/${seriesRepetitions}.\n`);
  }

  const userAgents = new Set(samples.map(({ report }) => report.userAgent));
  if (userAgents.size !== 1) {
    throw new Error('Measured runs used different browser user agents; refusing to aggregate incomparable results.');
  }

  const metric = (selector: (item: BenchmarkRunRecord) => number | null | undefined) =>
    summarize(samples, selector);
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
      compact: metric((item) => item.report.timingsMs?.compact),
      backupExport: metric((item) => item.report.backup?.exportMs),
      restoreStaging: metric((item) => item.report.backup?.stageMs),
      restoreCommit: metric((item) => item.report.backup?.commitMs),
      restore: metric((item) => item.report.backup?.restoreMs),
      restoreVerification: metric((item) => item.report.backup?.restoreVerificationMs),
    },
    recordsPerSecond: metric((item) => item.report.recordsPerSecond),
    queryLatencyMs: {
      vectorP50: metric((item) => item.report.queryLatencyMs?.vector.p50),
      vectorP95: metric((item) => item.report.queryLatencyMs?.vector.p95),
      vectorP99: metric((item) => item.report.queryLatencyMs?.vector.p99),
      hybridP50: metric((item) => item.report.queryLatencyMs?.hybrid.p50),
      hybridP95: metric((item) => item.report.queryLatencyMs?.hybrid.p95),
      hybridP99: metric((item) => item.report.queryLatencyMs?.hybrid.p99),
    },
    memoryBytes: {
      jsHeapBefore: metric((item) => item.report.memory?.beforeBytes),
      jsHeapAfter: metric((item) => item.report.memory?.afterBytes),
      demfBufferBytes: metric((item) => item.report.demfV2?.totalBufferBytes),
      wasmLinearMemoryBytes: metric((item) => item.report.demfV2?.wasmLinearMemoryBytes),
    },
    backupIntegrity: seriesIncludeBackupRestore
      ? {
          rootChecksums: samples.map(({ report }) => report.backup?.rootChecksum ?? null),
          allChecksumsValid: samples.every(({ report }) =>
            /^[a-f0-9]{64}$/.test(report.backup?.rootChecksum || ''),
          ),
          allRestoredSamplesValid: samples.every(
            ({ report }) =>
              report.backup?.restoredSampleIntegrity === true &&
              report.backup?.restoredSampleRecords === Math.min(100, seriesRecords),
          ),
        }
      : null,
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

const mode = process.argv
  .slice(2)
  .find((argument) =>
    argument.startsWith('--') &&
    argument !== '--records' &&
    !argument.startsWith('--records='),
  ) || '--browser';
const runners: Record<string, () => Promise<void>> = {
  '--browser': runBrowserKnowledgeBenchmark,
  '--test-embedding': runPretrainedEmbeddingBrowserTest,
  '--test-storage': runBrowserStorageTest,
  '--series': runBrowserBenchmarkSeries,
};
const runner = Object.hasOwn(runners, mode) ? runners[mode] : undefined;
if (!runner) throw new Error(`Unknown benchmark mode: ${mode}`);
await runner();
