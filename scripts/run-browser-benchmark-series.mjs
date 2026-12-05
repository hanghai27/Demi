import { spawn } from 'node:child_process';
import { readFile, unlink, writeFile } from 'node:fs/promises';

const records = Number.parseInt(process.env.DEMI_BENCHMARK_RECORDS || '1000000', 10);
const repetitions = Number.parseInt(process.env.DEMI_BENCHMARK_REPETITIONS || '3', 10);
const includeBackupRestore = process.env.DEMI_BENCHMARK_BACKUP === '1';
const warmups = 1;
const warmupRecords = Math.min(records, 100000);

if (!Number.isSafeInteger(records) || records < 1) {
  throw new RangeError('DEMI_BENCHMARK_RECORDS must be a positive safe integer.');
}
if (!Number.isSafeInteger(repetitions) || repetitions < 3 || repetitions > 10) {
  throw new RangeError('DEMI_BENCHMARK_REPETITIONS must be between 3 and 10.');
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
    ...Array.from({ length: warmups }, (_, index) =>
      `browser-knowledge-benchmark-warmup-${index + 1}.json`
    ),
    // Remove the full supported range so lowering repetitions cannot leave old samples.
    ...Array.from({ length: 10 }, (_, index) =>
      `browser-knowledge-benchmark-sample-${index + 1}.json`
    ),
  ];
  await Promise.all(reports.map(removeReportIfPresent));
}

async function runBrowserBenchmark(index, label, {
  backupRestore = includeBackupRestore,
  recordCount = records,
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
          'lexicalSearch', 'offlineVectorSearch', 'hybridSearch',
        ];
        for (const timing of requiredTimings) {
          if (!Number.isFinite(report.timingsMs?.[timing])) {
            throw new Error(`Benchmark ${label} is missing a valid ${timing} timing.`);
          }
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

await clearPreviousSeriesReports();

const completed = [];
for (let index = 1; index <= warmups; index += 1) {
  // Warm up write/read/search paths, but do not repeat the expensive full restore.
  // Restore remains enabled for every measured sample below.
  const result = await runBrowserBenchmark(index, `warmup-${index}`, {
    backupRestore: false,
    recordCount: warmupRecords,
  });
  completed.push(result);
  process.stdout.write(`Completed warm-up ${index}/${warmups}.\n`);
}

const samples = [];
for (let index = 1; index <= repetitions; index += 1) {
  const result = await runBrowserBenchmark(index, `sample-${index}`);
  samples.push(result);
  process.stdout.write(`Completed measured run ${index}/${repetitions}.\n`);
}

const userAgents = new Set(samples.map(({ report }) => report.userAgent));
if (userAgents.size !== 1) {
  throw new Error('Measured runs used different browser user agents; refusing to aggregate incomparable results.');
}

const metric = (selector) => summarize(samples, selector);
const summary = {
  benchmark: 'chromium-indexeddb-repeat-series',
  syntheticDataOnly: true,
  records,
  backupRestoreIncluded: includeBackupRestore,
  warmupBackupRestoreIncluded: false,
  warmupRuns: warmups,
  warmupRecords,
  measuredRuns: repetitions,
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
    lexicalSearch: metric((item) => item.report.timingsMs?.lexicalSearch),
    offlineVectorSearch: metric((item) => item.report.timingsMs?.offlineVectorSearch),
    hybridSearch: metric((item) => item.report.timingsMs?.hybridSearch),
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
  },
  backupIntegrity: includeBackupRestore ? {
    rootChecksums: samples.map(({ report }) => report.backup?.rootChecksum ?? null),
    allChecksumsValid: samples.every(({ report }) =>
      /^[a-f0-9]{64}$/.test(report.backup?.rootChecksum || '')
    ),
    allRestoredSamplesValid: samples.every(({ report }) =>
      report.backup?.restoredSampleIntegrity === true &&
      report.backup?.restoredSampleRecords === Math.min(100, records)
    ),
  } : null,
  runs: [
    ...completed.map(({ label, filename }) => ({ label, filename, measured: false })),
    ...samples.map(({ label, filename }) => ({ label, filename, measured: true })),
  ],
  completedAt: new Date().toISOString(),
};

if (includeBackupRestore && !summary.metricsMs.restore) {
  throw new Error('Restore timings are missing; refusing to publish an incomplete baseline.');
}

await writeFile('browser-knowledge-benchmark-series.json', JSON.stringify(summary, null, 2));
process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
