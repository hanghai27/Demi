import 'fake-indexeddb/auto';
import {
  countKnowledgeRecords,
  deleteKnowledgeDatabase,
  getKnowledgePage,
  putKnowledgeRecords,
  searchKnowledgeCandidates,
} from '../src/storage/knowledgeDatabase.js';

const TOTAL = Number.parseInt(process.env.DEMI_BENCHMARK_RECORDS || '1000000', 10);
const BATCH_SIZE = 1000;

if (!Number.isSafeInteger(TOTAL) || TOTAL < 1) {
  throw new RangeError('DEMI_BENCHMARK_RECORDS phải là số nguyên dương.');
}

const now = () => performance.now();
const elapsed = (start) => Number((now() - start).toFixed(2));

function createSyntheticBatch(offset, size) {
  return Array.from({ length: size }, (_, index) => {
    const sequence = offset + index;
    const topic = sequence % 100;
    return {
      id: `benchmark-${String(sequence).padStart(8, '0')}`,
      question: `Dữ liệu benchmark chủ đề ${topic}: tình huống giao thông số ${sequence}`,
      answer: `Bản ghi tổng hợp chỉ dùng đo hiệu năng, không phải kiến thức pháp luật hay tư vấn thực tế. Mã ${sequence}.`,
      keywords: ['benchmark', `chude-${topic}`, 'giao thông'],
      categoryId: `benchmark-${topic}`,
      status: 'approved',
      trustLevel: 'user_provided',
    };
  });
}

async function main() {
  await deleteKnowledgeDatabase().catch(() => {});
  const writeStarted = now();
  let inserted = 0;

  for (let offset = 0; offset < TOTAL; offset += BATCH_SIZE) {
    const size = Math.min(BATCH_SIZE, TOTAL - offset);
    await putKnowledgeRecords(createSyntheticBatch(offset, size), {
      source: 'learned',
      batchSize: BATCH_SIZE,
    });
    inserted += size;
    if (inserted % 100000 === 0 || inserted === TOTAL) {
      process.stdout.write(`Inserted ${inserted}/${TOTAL}\n`);
    }
  }

  const writeMs = elapsed(writeStarted);
  const countStarted = now();
  const count = await countKnowledgeRecords('learned');
  const countMs = elapsed(countStarted);

  const pageStarted = now();
  const page = await getKnowledgePage({ source: 'learned', limit: 50 });
  const pageMs = elapsed(pageStarted);

  const searchStarted = now();
  const candidates = await searchKnowledgeCandidates('tình huống giao thông số 424242', {
    maxCandidates: 100,
  });
  const searchMs = elapsed(searchStarted);

  const result = {
    disclaimer: 'Synthetic benchmark data only; not real or verified knowledge.',
    recordsRequested: TOTAL,
    recordsWritten: inserted,
    recordsCounted: count,
    firstPageRecords: page.records.length,
    firstPageHasMore: page.hasMore,
    searchCandidates: candidates.length,
    timingsMs: {
      writeAllInBatches: writeMs,
      count: countMs,
      firstPage: pageMs,
      indexedSearch: searchMs,
    },
    recordsPerSecond: Math.round(inserted / (writeMs / 1000)),
    runtime: process.version,
    note: 'Node + fake-indexeddb measures functional throughput, not browser disk, quota, UI memory, or real-device performance.',
  };

  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  if (count !== TOTAL || inserted !== TOTAL || page.records.length !== Math.min(50, TOTAL)) {
    process.exitCode = 1;
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
