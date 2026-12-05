import test, { after, afterEach, beforeEach, describe } from 'node:test';
import { buildGenerationIndexRows, getGenerationRecordIndexKey, normalizeGenerationRecord, GenerationLifecycleManager, GENERATION_INDEX_STORES, GENERATION_STORE_NAMES, GENERATION_ACTIVE_POINTER_KEY, createGenerationStores, GenerationKnowledgeRepository } from './infrastructure/database/generationIndexing.js';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { buildKnowledgePack, validatePackRecords } from '../scripts/build-knowledge-pack.mjs';
import demiKnowledgeData from './data/demi-knowledge.json' with {
  type: 'json',
};
import { calculateCharacterSimilarity, calculateLevenshtein, calculateSimilarity, extractCharacterNgrams, findBestAnswer } from './engines/retrieval/chatbotEngine.js';
import { findNearDuplicateKnowledge, learnFromCommand, parseLearnCommandPayload } from './engines/learning/learningEngine.js';
import { createChatController, createMessageId, createChatOrchestrator, formatMessageTime, getNextStreamIndex, parseSlashCommand } from './features/chat/chatRuntime.js';
import { extractKeywords, normalizeSearchText, normalizeText } from './utils/textNormalization.js';
import { embedTextOffline, cosineSimilarity, getOfflineVectorKeys } from './engines/retrieval/offlineEmbedding.js';
import { PRETRAINED_EMBEDDING_DIMENSIONS, cosineQuantizedEmbedding, pretrainedEmbeddingKeys, quantizePretrainedEmbedding } from './engines/retrieval/pretrainedEmbedding.js';
import 'fake-indexeddb/auto';
import {
  clearPretrainedEmbeddingIndex,
  countKnowledgeRecords,
  createKnowledgeReviewProposal,
  deleteKnowledgeDatabase,
  deleteKnowledgeRecord,
  disableGenerationCutover,
  enableGenerationCutover,
  getGenerationCutoverConfig,
  getGenerationCutoverStatus,
  getKnowledgeMetadata,
  getKnowledgePage,
  getKnowledgeRecordsByIds,
  getKnowledgeReviewPage,
  getKnowledgeReviewProposals,
  getKnowledgeVersionPage,
  getKnowledgeVersions,
  KNOWLEDGE_DB_NAME,
  KNOWLEDGE_STORE,
  listKnowledgeRecords,
  mergeKnowledgeHistory,
  mergePretrainedEmbeddingIntoCurrentRecord,
  normalizeKnowledgeRecord,
  onGenerationChange,
  openKnowledgeDatabase,
  putKnowledgeRecord,
  putKnowledgeRecords,
  removeKnowledgePack,
  replaceKnowledgePack,
  replaceKnowledgeSource,
  requestResult,
  resolveKnowledgeReviewProposal,
  rollbackActiveGeneration,
  searchKnowledgeCandidates,
  searchKnowledgeHybridCandidates,
  searchKnowledgeVectors,
  setKnowledgeMetadata,
  transactionResult,
  verifyShadowParity,
} from './infrastructure/database/knowledgeDatabase.js';
import { createFullBackup, LEARNED_KEY, loadLearnedKnowledge, parseFullBackup, saveLearnedKnowledge, CHAT_STORAGE_KEY, CUSTOM_KNOWLEDGE_BASE_KEY, CUSTOM_KNOWLEDGE_KEY, LEARNING_SETTINGS_KEY, restoreFullBackup, clearChatHistory, createKnowledgeExport, getKnowledgeOverrides, loadCustomKnowledge, loadChatHistory, mergeKnowledgeEntries, parseKnowledgeFile, parseKnowledgeImport, saveCustomKnowledge, saveChatHistory, recordUnknownQuestion, loadUnknownQuestions, createKnowledgeExportReport, clearLearnedKnowledge, semanticDuplicate, resolveKnowledgeExportConflicts, createLearningSnapshot, restoreLearningSnapshot, loadLearningHistory, recordLearningHistory, deleteLearningHistoryEntry, clearLearningHistory, loadLearningSettings, saveLearningSettings } from './utils/chatStorage.js';
import { restoreFullBackupData } from './features/backup/backupService.js';
import { installKnowledgePack, parseKnowledgePackJsonl, sha256Hex } from './features/knowledge/knowledgePack.js';
import { createKnowledgeBackupStream, discardStagedKnowledgeRestore, stageKnowledgeRecordsRestore, stageKnowledgeRestore, commitStagedKnowledgeRestore, getKnowledgeRestoreStatus, cleanupIncompleteKnowledgeRestores, restoreKnowledgeStreamToGeneration } from './infrastructure/backup/knowledgeBackup.js';
import { getAllCustomKnowledge, getCustomKnowledgeCount, getCustomKnowledgePage, initializeCustomKnowledgeRepository, replaceAllCustomKnowledge, createLearnedKnowledgeReviewProposal, getAllLearnedKnowledge, getLearnedKnowledgeCount, getLearnedKnowledgePage, getLearnedKnowledgeVersions, getPendingLearnedKnowledgeReviews, initializeLearnedKnowledgeRepository, removeLearnedKnowledgeRecord, replaceAllLearnedKnowledge, resolveLearnedKnowledgeReview, saveLearnedKnowledgeRecord } from './infrastructure/database/repositories.js';
import { createKnowledgeSearchClient } from './infrastructure/workers/workerClients.js';
import { acquireLegacyKnowledgeWriteBarrier, createLegacyKnowledgeWriteTransaction, GENERATION_CUTOVER_KEY, getLegacyKnowledgeWriteRevision, LEGACY_KNOWLEDGE_DUAL_WRITE_KEY, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, LEGACY_KNOWLEDGE_WRITE_REVISION_KEY, releaseLegacyKnowledgeWriteBarrier } from './infrastructure/database/legacyKnowledgeWriteBarrier.js';
import { initializeDemi } from './app/bootstrap/useDemiBootstrap.js';

after(async () => {
  await deleteKnowledgeDatabase();
});

test('stops bootstrap immediately when its AbortSignal is already cancelled', async () => {
  const controller = new AbortController();
  controller.abort();

  await assert.rejects(
    initializeDemi({
      knowledgeData: { qaData: [] },
      baseDataSignature: 'test-signature',
      searchClient: {
        search: async () => ({ result: null }),
        searchDetailed: async () => ({ result: null }),
        installEmbeddingModel: async () => undefined,
        removeEmbeddingModel: async () => undefined,
        installPack: async () => undefined,
        dispose: () => {},
      },
      signal: controller.signal,
    }),
    (error: Error) => error.name === 'AbortError',
  );
});

test('stops the active bootstrap step when its AbortSignal fires during progress', async () => {
  const controller = new AbortController();
  const progress: Array<{ name: string, label: string, status: string }> = [];

  await assert.rejects(
    initializeDemi({
      knowledgeData: { qaData: [] },
      baseDataSignature: 'test-signature',
      searchClient: {
        search: async () => ({ result: null }),
        searchDetailed: async () => ({ result: null }),
        installEmbeddingModel: async () => undefined,
        removeEmbeddingModel: async () => undefined,
        installPack: async () => undefined,
        dispose: () => {},
      },
      signal: controller.signal,
      onProgress: (step) => {
        progress.push(step);
        if (step.name === 'environment' && step.status === 'running') {
          controller.abort();
        }
      },
    }),
    (error: Error) => error.name === 'AbortError',
  );

  assert.equal(progress.some((step) => step.status === 'complete'), false);
  assert.equal(progress.at(-1)?.status, 'cancelled');
});

describe("build-knowledge-pack.test.mjs", () => {
const validRecord = {
  id: 'conversation-greeting-001',
  title: 'Mở đầu cuộc trò chuyện lịch sự',
  content: 'Có thể bắt đầu bằng lời chào phù hợp với thời điểm và mối quan hệ.',
  categoryId: 'communication',
  status: 'published',
  trustLevel: 'curated',
  provenance: {
    type: 'authored',
    reference: 'Demi editorial team: communication guide v1',
    license: 'CC-BY-4.0',
  },
};

test('builds a JSONL pack and deterministic SHA-256 manifest', () => {
  const first = buildKnowledgePack([validRecord], {
    packId: 'communication.vi',
    locale: 'vi',
    categoryId: 'communication',
  });
  const second = buildKnowledgePack([validRecord], {
    packId: 'communication.vi',
    locale: 'vi',
    categoryId: 'communication',
  });

  assert.equal(first.manifest.recordCount, 1);
  assert.equal(first.manifest.format, 'jsonl');
  assert.equal(first.manifest.sha256, second.manifest.sha256);
  assert.equal(first.jsonl.endsWith('\n'), true);
});

test('rejects duplicate content, unreviewed records, and missing provenance', () => {
  assert.throws(() => validatePackRecords([
    validRecord,
    { ...validRecord, id: 'conversation-greeting-002' },
  ]), /trùng nội dung/);

  assert.throws(() => validatePackRecords([
    { ...validRecord, status: 'draft' },
  ]), /published/);

  assert.throws(() => validatePackRecords([
    { ...validRecord, provenance: undefined },
  ]), /nguồn gốc/);
});

test('rejects duplicate IDs and invalid pack metadata', () => {
  assert.throws(() => validatePackRecords([
    validRecord,
    { ...validRecord, title: 'Một kiến thức khác', id: validRecord.id },
  ]), /ID.*trùng/);

  assert.throws(() => buildKnowledgePack([validRecord], {
    packId: '../unsafe',
    locale: 'vi',
    categoryId: 'communication',
  }), /packId/);

  assert.throws(() => buildKnowledgePack([
    { ...validRecord, id: 'x'.repeat(160) },
  ], {
    packId: 'communication.vi',
    locale: 'vi',
    categoryId: 'communication',
  }), /ID bản ghi/);
});
});

describe("chatbotEngine.test.ts", () => {
const { qaData, suggestedQuestions } = demiKnowledgeData;

function assertUniqueIds<T extends { id: string }>(items: readonly T[]) {
  assert.equal(new Set(items.map(({ id }) => id)).size, items.length);
}

test('normalizes Unicode canonically without removing language-specific marks', () => {
  assert.equal(normalizeText('  E\u0301COLE   中 文  '), 'école 中 文');
  assert.equal(normalizeText('العَرَبِيَّة'), 'العَرَبِيَّة');
  assert.equal(normalizeText(null), '');
  assert.equal(normalizeSearchText('  Câu hỏi ĐẶC BIỆT  '), 'cau hoi đac biet');
  assert.equal(normalizeSearchText('العَرَبِيَّة'), 'العَرَبِيَّة');
});

test('tokenizes every Unicode letter, including single-character alphabet items', () => {
  assert.deepEqual(extractKeywords('A B 中文 العربية é'), [
    'a', 'b', '中文', 'العربية', 'é',
  ]);
});

test('character n-grams and similarity are deterministic for multilingual text', () => {
  assert.deepEqual(extractCharacterNgrams('中文学习', 2), ['中文', '文学', '学习']);
  assert.equal(calculateCharacterSimilarity('hello world', 'hello world'), 1);
  assert.equal(calculateSimilarity('École', 'e\u0301cole'), 1);
  assert.ok(calculateSimilarity('explain an algorithm', 'explain the algorithm') > 0.3);
});

test('Levenshtein counts Unicode code points and handles empty strings', () => {
  assert.equal(calculateLevenshtein('🙂', ''), 1);
  assert.equal(calculateLevenshtein('café', 'cafe'), 1);
  assert.equal(calculateLevenshtein('', '中文'), 2);
});

test('bundled starter questions and records are generic and have unique IDs', () => {
  assert.ok(suggestedQuestions.length > 0);
  assert.ok(qaData.length > 0);
  assertUniqueIds(suggestedQuestions);
  assertUniqueIds(qaData);
  assert.ok(suggestedQuestions.every(({ id, topic, question }) =>
    id.trim() && topic.trim() && question.trim()
  ));
  assert.ok(suggestedQuestions.every(({ id, topic, question }) =>
    !['sug-capabilities', 'sug-translation', 'sug-privacy'].includes(id) &&
    !['Dịch thuật', 'Khả năng AI', 'Quyền riêng tư'].includes(topic) &&
    !/Demi có thể hỗ trợ những lĩnh vực nào\?|Dữ liệu trò chuyện của Demi được xử lý ở đâu\?/u.test(question)
  ));
  assert.ok(qaData.every(({ id, keywords, answer }) =>
    id.trim() && keywords.length > 0 && keywords.every((word) => word.trim()) && answer.trim()
  ));
  assert.equal(demiKnowledgeData.legalSources.length, 0);
});

test('exact knowledge lookup works across languages without source-specific rules', () => {
  const entry = {
    id: 'alphabet',
    question: 'What is the first letter?',
    keywords: ['first letter of the alphabet'],
    answer: 'A.',
  };
  assert.equal(findBestAnswer('WHAT is the first letter?', [entry]).answer, 'A.');
  assert.equal(findBestAnswer('Câu hỏi không có dữ kiện', []).status, 'unknown');
});

test('starter prompts offer general topics without pretending the static index answers all of them', () => {
  assert.ok(suggestedQuestions.some(({ id }) => id === 'sug-ideas'));
  assert.ok(suggestedQuestions.some(({ id }) => id === 'sug-research'));
  const alphabet = findBestAnswer('english alphabet', qaData);
  assert.equal(alphabet.status, 'matched');
  assert.match(alphabet.answer, /\b26\b/);
  assert.equal(findBestAnswer('unseen query with no evidence', qaData).status, 'unknown');
});

test('unapproved learned knowledge is not returned as a fact', () => {
  const result = findBestAnswer('What is a pending answer?', [{
    id: 'pending',
    question: 'What is a pending answer?',
    answer: 'Not approved.',
    status: 'pending',
  }]);
  assert.equal(result.status, 'unknown');
});

test('learning command creates a new record or an explicit duplicate review proposal', () => {
  const first = learnFromCommand('What is a token? | A unit of text.', []);
  assert.equal(first.ok, true);
  if (!first.ok) return;
  assert.equal(first.reviewRequired, false);

  const duplicate = learnFromCommand('What is a token? | Updated definition.', [first.entry]);
  assert.equal(duplicate.ok, true);
  if (!duplicate.ok) return;
  assert.equal(duplicate.reviewRequired, true);
  assert.equal(duplicate.duplicate.answer, 'A unit of text.');
  assert.equal(duplicate.entry.status, 'pending_review');
  assert.equal(duplicate.entry.answer, 'Updated definition.');
});

test('learning command validates syntax and bounded text', () => {
  assert.equal(learnFromCommand('question only', []).ok, false);
  assert.equal(learnFromCommand(' | answer', []).ok, false);
  assert.equal(learnFromCommand('question | ', []).ok, false);
});

test('time formatting, unique message IDs, and stream progress handle boundary values', () => {
  assert.equal(formatMessageTime(new Date(2024, 10, 5, 9, 7)), '09:07');
  assert.equal(formatMessageTime(new Date(Number.NaN)), '00:00');
  assert.equal(getNextStreamIndex(10, 0, 3), 3);
  assert.equal(getNextStreamIndex(10, 8, 3), 10);
  assert.equal(getNextStreamIndex(0, 0, 3), 0);

  const ids = Array.from({ length: 25 }, () => createMessageId('msg'));
  assert.equal(new Set(ids).size, ids.length);
});

test('parseSlashCommand and findNearDuplicateKnowledge select exact command args and strongest match', () => {
  assert.equal(parseSlashCommand('Xin chào Demi'), null);
  assert.deepEqual(parseSlashCommand('  /HELP  '), { name: 'help', args: '' });
  assert.deepEqual(parseSlashCommand('/clear'), { name: 'clear', args: '' });
  assert.deepEqual(parseSlashCommand('/learn Câu hỏi?\n| Câu trả lời\nnhiều dòng'), {
    name: 'learn',
    args: 'Câu hỏi?\n| Câu trả lời\nnhiều dòng',
  });
  assert.equal(parseLearnCommandPayload('Câu hỏi? | Trả lời').ok, true);

  const best = findNearDuplicateKnowledge('Thuật toán sắp xếp nhanh', [
    { id: '1', question: 'Thuật toán sắp xếp nổi bọt' },
    { id: '2', question: 'Thuật toán sắp xếp nhanh hoạt động thế nào' },
  ]);
  assert.equal(best?.item.id, '2');
  assert.equal(findNearDuplicateKnowledge('Thuật toán sắp xếp nhanh', [
    { id: '2', question: 'Thuật toán sắp xếp nhanh' },
  ], { excludeId: '2' }), null);
});
});

describe("embedding.test.ts", () => {
test('offline embedding is deterministic and produces sparse index keys', () => {
  const left = embedTextOffline('Học một ngôn ngữ mới từng bước');
  const repeated = embedTextOffline('Học một ngôn ngữ mới từng bước');
  const different = embedTextOffline('Tính diện tích của hình tam giác');

  assert.equal(left.length, 128);
  assert.deepEqual([...left], [...repeated]);
  assert.ok(cosineSimilarity(left, repeated) > 0.999);
  assert.ok(cosineSimilarity(left, different) < 0.9);
  assert.ok(getOfflineVectorKeys('ngôn ngữ').length > 0);
});

test('offline embedding retains Unicode and supports Latin accent variants', () => {
  assert.ok(cosineSimilarity(
    embedTextOffline('Câu hỏi về ngôn ngữ'),
    embedTextOffline('Cau hoi ve ngon ngu')
  ) > 0.6);
  assert.ok(cosineSimilarity(
    embedTextOffline('中文学习'),
    embedTextOffline('中文学习')
  ) > 0.999);
});

test('offline embedding validates input and vector dimensions', () => {
  assert.throws(() => embedTextOffline(123), /phải là chuỗi/);
  assert.throws(() => embedTextOffline('test', 8), /Số chiều/);
  assert.throws(() => cosineSimilarity(new Float32Array(2), new Float32Array(3)), /cùng số chiều/);
});

test('quantizes pretrained vectors and computes cosine for scaled inputs', () => {
  const source = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  source[0] = 0.8;
  source[1] = 0.6;
  const quantized = quantizePretrainedEmbedding(source);
  const scaledQuery = Float32Array.from(source, (value) => value * 10);

  assert.ok(quantized instanceof Int8Array);
  assert.equal(quantized.length, PRETRAINED_EMBEDDING_DIMENSIONS);
  assert.ok(Math.abs(cosineQuantizedEmbedding(quantized, source) - 1) < 0.01);
  assert.ok(Math.abs(cosineQuantizedEmbedding(quantized, scaledQuery) - 1) < 0.01);
  assert.equal(pretrainedEmbeddingKeys(source).length, 2);
});

test('pretrained embedding rejects malformed and empty vectors', () => {
  const zero = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  const valid = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  valid[0] = 1;
  const nonFinite = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  nonFinite[0] = Number.NaN;

  assert.throws(() => quantizePretrainedEmbedding(new Float32Array(8)), /không hợp lệ/i);
  assert.throws(() => cosineQuantizedEmbedding(new Int8Array(8), new Float32Array(9)), /khác kích thước/i);
  assert.throws(() => quantizePretrainedEmbedding(zero), /không được rỗng/i);
  assert.throws(() => quantizePretrainedEmbedding(nonFinite), /không hữu hạn/i);
  assert.throws(() => pretrainedEmbeddingKeys(zero), /không được rỗng/i);
  assert.throws(() => pretrainedEmbeddingKeys(new Float32Array(8)), /không hợp lệ/i);
  assert.throws(() => pretrainedEmbeddingKeys(valid, 0), /Số khóa/i);
  assert.throws(() => cosineQuantizedEmbedding(
    new Int8Array(PRETRAINED_EMBEDDING_DIMENSIONS),
    new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS).fill(1)
  ), /vector rỗng/i);
});

test('pretrained cosine rejects non-finite query vectors', () => {
  const source = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  source[0] = 1;
  const quantized = quantizePretrainedEmbedding(source);
  const query = Float32Array.from(source);
  query[1] = Number.POSITIVE_INFINITY;

  assert.throws(() => cosineQuantizedEmbedding(quantized, query), /không hữu hạn/i);
});
});

describe("backupService.test.ts", () => {
const bundledKnowledge = {
  suggestedQuestions: [],
  legalSources: [],
  qaData: [],
};

class MemoryStorage implements Storage {
  values = new Map<string, string>();

  get length() {
    return this.values.size;
  }

  clear() {
    this.values.clear();
  }

  key(index: number) {
    return [...this.values.keys()][index] ?? null;
  }

  getItem(key: string) {
    return this.values.get(key) ?? null;
  }

  setItem(key: string, value: string) {
    this.values.set(key, String(value));
  }

  removeItem(key: string) {
    this.values.delete(key);
  }
}

function makeBackup(storage: MemoryStorage, learned: object[], history = {
  versions: [],
  reviews: [],
}) {
  return parseFullBackup(JSON.stringify(createFullBackup(
    bundledKnowledge,
    storage,
    { [LEARNED_KEY]: learned },
    history,
  )));
}

beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('restores full backup data, review proposals, and version history', async () => {
  const storage = new MemoryStorage();
  const oldRecord = {
    id: 'legacy-old',
    question: 'Legacy knowledge?',
    answer: 'Original answer.',
  };
  await putKnowledgeRecords([oldRecord], { source: 'learned' });
  await createKnowledgeReviewProposal({
    recordId: oldRecord.id,
    source: 'learned',
    proposedRecord: {
      ...oldRecord,
      answer: 'Reviewed proposal.',
    },
    similarity: 0.9,
  });
  const history = {
    versions: await getKnowledgeVersions(oldRecord.id, { source: 'learned' }),
    reviews: await getKnowledgeReviewProposals({ status: 'pending_review' }),
  };
  const replacement = {
    id: 'restored-entry',
    question: 'Restored knowledge?',
    answer: 'Restored answer.',
    keywords: ['restored'],
    status: 'approved',
  };
  saveLearnedKnowledge([oldRecord], storage);
  const backup = makeBackup(storage, [replacement], history);

  const result = await restoreFullBackupData(
    backup,
    bundledKnowledge,
    { storage },
  );

  assert.equal(result.committed, true);
  assert.equal((await searchKnowledgeCandidates('Restored knowledge?'))
    .some((record) => record.id === replacement.id), true);
  assert.equal((await searchKnowledgeCandidates('Legacy knowledge?'))
    .some((record) => record.id === oldRecord.id), false);
  assert.equal((await getKnowledgeVersions(oldRecord.id, { source: 'learned' })).length, 1);
  assert.equal((await getKnowledgeReviewProposals({ status: 'pending_review' })).length, 1);
  assert.deepEqual(loadLearnedKnowledge(storage), [replacement]);
});

test('restores a legacy schema backup into IndexedDB without dropping learned data', async () => {
  const storage = new MemoryStorage();
  const legacyRecord = {
    id: 'legacy-backup-record',
    question: 'Legacy backup question?',
    answer: 'Recovered from the old backup.',
    keywords: ['legacy'],
  };
  const { knowledgeHistory: _history, ...legacyPayload } = createFullBackup(
    bundledKnowledge,
    storage,
    { [LEARNED_KEY]: [legacyRecord] },
  );
  const backup = parseFullBackup(JSON.stringify({
    ...legacyPayload,
    schemaVersion: 1,
  }));

  await restoreFullBackupData(backup, bundledKnowledge, { storage });

  assert.equal((await searchKnowledgeCandidates('Legacy backup question?'))
    .some((record) => record.id === legacyRecord.id), true);
  assert.deepEqual(loadLearnedKnowledge(storage), [legacyRecord]);
});

test('rolls back localStorage and preserves all active IndexedDB data on commit failure', async () => {
  const storage = new MemoryStorage();
  const currentRecord = {
    id: 'current-record',
    question: 'Current knowledge?',
    answer: 'Keep this.',
  };
  const backupRecord = {
    id: 'backup-record',
    question: 'Backup knowledge?',
    answer: 'Restore this.',
    keywords: ['backup'],
    status: 'approved',
  };
  await putKnowledgeRecords([currentRecord], { source: 'learned' });
  saveLearnedKnowledge([currentRecord], storage);
  const previousStorage = loadLearnedKnowledge(storage);
  const backup = makeBackup(storage, [backupRecord]);
  const prototype = IDBObjectStore.prototype;
  const originalPut = prototype.put;

  prototype.put = function (...args) {
    const request = originalPut.apply(this, args);
    if (this.name === 'knowledge') {
      queueMicrotask(() => this.transaction.abort());
    }
    return request;
  };
  try {
    await assert.rejects(restoreFullBackupData(
      backup,
      bundledKnowledge,
      { storage },
    ));
  } finally {
    prototype.put = originalPut;
  }

  assert.equal((await searchKnowledgeCandidates('Current knowledge?'))
    .some((record) => record.id === currentRecord.id), true);
  assert.equal((await searchKnowledgeCandidates('Backup knowledge?'))
    .some((record) => record.id === backupRecord.id), false);
  assert.deepEqual(loadLearnedKnowledge(storage), previousStorage);
});

test('keeps active data and legacy storage when staging hits an IndexedDB quota error', async () => {
  const storage = new MemoryStorage();
  const currentRecord = {
    id: 'legacy-record',
    question: 'Legacy question?',
    answer: 'Preserve during failure.',
    keywords: [],
  };
  const incomingRecord = {
    id: 'incoming-record',
    question: 'Incoming question?',
    answer: 'Should not be applied.',
    keywords: ['incoming'],
    status: 'approved',
  };
  await putKnowledgeRecords([currentRecord], { source: 'learned' });
  saveLearnedKnowledge([currentRecord], storage);
  const backup = makeBackup(storage, [incomingRecord]);
  const prototype = IDBObjectStore.prototype;
  const originalPut = prototype.put;
  const originalAdd = prototype.add;
  const failStagingWrite = function (this: IDBObjectStore) {
    if (this.name === 'restoreStaging') {
      throw new DOMException('Simulated quota exceeded', 'QuotaExceededError');
    }
  };
  prototype.put = function (...args) {
    failStagingWrite.call(this);
    return originalPut.apply(this, args);
  };
  prototype.add = function (...args) {
    failStagingWrite.call(this);
    return originalAdd.apply(this, args);
  };
  try {
    await assert.rejects(restoreFullBackupData(
      backup,
      bundledKnowledge,
      { storage },
    ), /quota|Quota/i);
  } finally {
    prototype.put = originalPut;
    prototype.add = originalAdd;
  }

  assert.equal((await searchKnowledgeCandidates('Legacy question?'))
    .some((record) => record.id === currentRecord.id), true);
  assert.deepEqual(loadLearnedKnowledge(storage), [currentRecord]);
});
});

describe("chatOrchestrator.test.ts", () => {
test('uses the worker search result when the knowledge index is ready', async () => {
  const expected = {
    status: 'matched',
    answer: 'Từ worker',
    score: 1,
    question: 'câu hỏi',
    entry: { id: 'one' },
  };
  const orchestrator = createChatOrchestrator({
    getSearchClient: () => ({
      searchDetailed: async () => ({ result: expected, candidates: [{ id: 'one' }] }),
    }),
    isIndexReady: () => true,
    getBundledKnowledge: () => [],
  });

  assert.deepEqual(await orchestrator.retrieve('câu hỏi'), {
    result: expected,
    retrievedContext: [{ id: 'one' }],
  });
});

test('falls back from worker to lexical search and then to bundled knowledge', async () => {
  const errors: string[] = [];
  let bundledFallbackUsed = false;
  const orchestrator = createChatOrchestrator({
    getSearchClient: () => ({
      searchDetailed: async () => { throw new Error('worker failure'); },
    }),
    isIndexReady: () => true,
    getBundledKnowledge: () => {
      bundledFallbackUsed = true;
      return [];
    },
    onSearchError: (error) => { errors.push(error instanceof Error ? error.message : String(error)); },
    lexicalSearch: async () => { throw new Error('database failure'); },
  });

  const result = await orchestrator.retrieve('zxcvbnm query');

  assert.equal(result.result.status, 'unknown');
  assert.deepEqual(result.retrievedContext, []);
  assert.equal(bundledFallbackUsed, true);
  assert.deepEqual(errors, ['worker failure', 'database failure']);
});

test('uses the LLM only for loaded models and eligible retrieval results', () => {
  const orchestrator = createChatOrchestrator({
    getSearchClient: () => null,
    isIndexReady: () => false,
    getBundledKnowledge: () => [],
  });

  assert.equal(orchestrator.shouldUseLLM({ status: 'unknown' }, 'loaded'), true);
  assert.equal(orchestrator.shouldUseLLM({ status: 'unknown' }, 'not-loaded'), false);
  assert.equal(orchestrator.shouldUseLLM({ status: 'ambiguous' }, 'loaded'), false);
  assert.equal(orchestrator.shouldUseLLM({
    status: 'matched',
    score: 0.8,
    entry: { category: 'general' },
  }, 'loaded'), true);
});

test('createChatController executes /clear without ghost user messages and guards unknown commands', () => {
  const replies: string[] = [];
  let messages: Array<{ id: string, sender: string, text: string }> = [
    { id: 'u1', sender: 'user', text: 'Xin chào' },
  ];
  let stopped = 0;
  let cleared = 0;

  const controller = createChatController({
    isTyping: false,
    isStreaming: false,
    isDataLoading: false,
    setMessages: (updater) => {
      messages = typeof updater === 'function' ? updater(messages) : updater;
    },
    messages,
    knowledgeData: { qaData: [] },
    searchClientRef: { current: null },
    indexReadyRef: { current: false },
    clearAllTimers: () => {},
    setIsTyping: () => {},
    setIsStreaming: () => {},
    appendBotReply: (text) => { replies.push(text); },
    handleLearnCommand: () => {},
    handleImportButtonClick: () => {},
    handleExportButtonClick: () => {},
    clearLLMIdleUnload: () => {},
    thinkingTimerRef: { current: null },
    llmState: { status: 'not-loaded' },
    llmClientRef: { current: null },
    setUnknownQuestions: () => {},
    startTypewriterReply: () => {},
    scheduleLLMIdleUnload: () => {},
    beginLLMGeneration: () => 1,
    activeBotIdRef: { current: null },
    setLLMState: () => {},
    isCurrentLLMGeneration: () => true,
    stopStreamingCleanly: () => { stopped += 1; },
    clearConversation: () => {
      cleared += 1;
      messages = [];
    },
  });

  controller.handleSendMessage('/unknowncmd');
  assert.equal(replies.at(-1), 'Không nhận diện được lệnh. Gõ /help để xem lệnh hỗ trợ.');
  assert.equal(messages.length, 2);

  controller.handleSendMessage('/clear');
  assert.equal(stopped, 1);
  assert.equal(cleared, 1);
  assert.deepEqual(messages, []);
});
});

describe("knowledgePack.test.ts", () => {
beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('parses JSONL pack records and applies manifest metadata', () => {
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: 'a'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  const records = parseKnowledgePackJsonl(
    JSON.stringify({ id: 'greeting', title: 'Chào hỏi', content: 'Chào hỏi lịch sự.', status: 'published', trustLevel: 'curated', provenance: { type: 'authored', reference: 'Test editorial source', license: 'CC-BY-4.0' } }),
    manifest
  );
  assert.equal(records[0].locale, 'vi');
  assert.equal(records[0].categoryId, 'communication');
  assert.equal(records[0].title, 'Chào hỏi');
});

test('rejects empty packs, duplicate IDs, and duplicate normalized knowledge', () => {
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: 'a'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  assert.throws(() => parseKnowledgePackJsonl('', { ...manifest, recordCount: 0 }), /Số bản ghi/);

  const base = {
    status: 'published',
    trustLevel: 'curated',
    provenance: { type: 'authored', reference: 'Editorial source', license: 'CC-BY-4.0' },
  };
  const duplicateId = [
    { ...base, id: 'same', title: 'Tiêu đề thứ nhất', content: 'Nội dung thứ nhất' },
    { ...base, id: 'same', title: 'Tiêu đề thứ hai', content: 'Nội dung thứ hai' },
  ].map((record) => JSON.stringify(record)).join('\n');
  assert.throws(() => parseKnowledgePackJsonl(duplicateId, { ...manifest, recordCount: 2 }), /ID trùng/);

  const duplicateContent = [
    { ...base, id: 'first', title: 'Chào hỏi lịch sự', content: 'Tôn trọng người đối diện.' },
    { ...base, id: 'second', title: 'CHÀO HỎI LỊCH SỰ!', content: 'TÔN TRỌNG NGƯỜI ĐỐI DIỆN.' },
  ].map((record) => JSON.stringify(record)).join('\n');
  assert.throws(() => parseKnowledgePackJsonl(duplicateContent, { ...manifest, recordCount: 2 }), /trùng nội dung/);
});

test('rejects invalid JSONL, unsupported format, and mismatched record counts', () => {
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: 'a'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  assert.throws(() => parseKnowledgePackJsonl('{bad json', manifest), /Dòng JSONL/);
  assert.throws(() => parseKnowledgePackJsonl('', manifest), /khai báo 1 bản ghi/);
  assert.throws(() => parseKnowledgePackJsonl('{}', { ...manifest, format: 'json' }), /JSONL/);
});

test('verifies checksum and installs a knowledge pack into IndexedDB', async () => {
  const contents = [
    JSON.stringify({
      id: 'greeting-1',
      title: 'Chào hỏi',
      content: 'Khi gặp người khác, có thể mở đầu bằng lời chào phù hợp.',
      status: 'published',
      trustLevel: 'curated',
      provenance: { type: 'authored', reference: 'Demi communication guide', license: 'CC-BY-4.0' },
    }),
  ].join('\n');
  const buffer = new TextEncoder().encode(contents);
  const checksum = await sha256Hex(buffer);
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    version: '2026.1',
    recordCount: 1,
    format: 'jsonl',
    sha256: checksum,
    locale: 'vi',
    categoryId: 'communication',
  };
  const file = {
    size: buffer.byteLength,
    arrayBuffer: async () => buffer.buffer,
    text: async () => contents,
  };

  const installed = await installKnowledgePack({ manifest, file });
  assert.equal(installed.written, 1);
  assert.equal(installed.packId, 'communication.vi');

  const results = await searchKnowledgeCandidates('Chào hỏi');
  assert.equal(results.some((record) => record.id === 'communication.vi:greeting-1'), true);
});

test('rejects a corrupted pack before replacing installed records', async () => {
  const contents = JSON.stringify({
    id: 'communication.vi:greeting-1',
    title: 'Chào hỏi',
    content: 'Nội dung đúng.',
  });
  const buffer = new TextEncoder().encode(contents);
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: '0'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  const file = {
    size: buffer.byteLength,
    arrayBuffer: async () => buffer.buffer,
    text: async () => contents,
  };

  await assert.rejects(installKnowledgePack({ manifest, file }), /Checksum SHA-256/);
  assert.deepEqual(await searchKnowledgeCandidates('Chào hỏi'), []);
});
});

describe("knowledgeBackup.test.ts", () => {
beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

async function backupText() {
  return new Response(createKnowledgeBackupStream({ chunkSize: 2 })).text();
}

test('streams backup in bounded checksummed chunks and atomically restores it', async () => {
  await putKnowledgeRecords([
    { id: 'a', question: 'Câu hỏi A', answer: 'Trả lời A' },
    { id: 'b', question: 'Câu hỏi B', answer: 'Trả lời B' },
    { id: 'c', question: 'Câu hỏi C', answer: 'Trả lời C' },
  ], { source: 'learned' });

  const backup = await backupText();
  assert.equal(backup.includes('"type":"header"'), true);
  assert.equal(backup.includes('"type":"chunk"'), true);

  await putKnowledgeRecords([
    { id: 'temporary', question: 'Dữ liệu tạm', answer: 'Sẽ bị thay thế.' },
  ], { source: 'learned' });
  const staged = await stageKnowledgeRestore(new Blob([backup]), { batchSize: 1 });
  assert.equal(staged.records, 3);
  assert.equal((await getKnowledgeRestoreStatus(staged.restoreId)).state, 'staged');
  assert.equal(await countKnowledgeRecords(), 4);

  const committed = await commitStagedKnowledgeRestore(staged.restoreId);
  assert.equal(committed.committed, true);
  assert.equal(await countKnowledgeRecords(), 3);
  assert.equal((await searchKnowledgeCandidates('Câu hỏi C')).some((item) => item.id === 'c'), true);
  assert.equal((await searchKnowledgeCandidates('Dữ liệu tạm')).length, 0);
});

test('rejects duplicate records in a checksummed streaming backup during staging', async () => {
  await putKnowledgeRecords([
    { id: 'active', question: 'Dữ liệu đang dùng', answer: 'Cần được giữ.' },
    { id: 'active-2', question: 'Dữ liệu đang dùng thứ hai', answer: 'Cũng cần được giữ.' },
  ], { source: 'learned' });
  const lines = (await backupText()).split('\n').filter(Boolean)
    .map((line) => JSON.parse(line));
  const firstChunk = lines.find((item) => item.type === 'chunk');
  assert.ok(firstChunk);
  assert.ok(firstChunk.records.length >= 2);
  firstChunk.records[1] = structuredClone(firstChunk.records[0]);

  let chain = '0'.repeat(64);
  for (const item of lines) {
    if (item.type !== 'chunk') continue;
    const payload = new TextEncoder().encode(JSON.stringify(item.records));
    item.checksum = await sha256Hex(payload);
    chain = await sha256Hex(new TextEncoder().encode(
      `${chain}:${item.index}:${item.checksum}`
    ));
    item.chain = chain;
  }
  const end = lines.find((item) => item.type === 'end');
  end.rootChecksum = chain;
  const duplicateBackup = lines.map((item) => JSON.stringify(item)).join('\n') + '\n';

  await assert.rejects(
    stageKnowledgeRestore(new Blob([duplicateBackup])),
    /trùng/
  );
  assert.equal((await searchKnowledgeCandidates('Dữ liệu đang dùng')).length, 2);
});

test('rejects a corrupted chunk checksum without changing active knowledge', async () => {
  await putKnowledgeRecords([
    { id: 'keep', question: 'Dữ liệu đang dùng', answer: 'Không được mất.' },
  ], { source: 'learned' });
  const backup = await backupText();
  const corrupted = backup.replace('Không được mất.', 'Nội dung bị sửa.');
  await assert.rejects(stageKnowledgeRestore(new Blob([corrupted])), /Checksum|Manifest/);
  assert.equal(await countKnowledgeRecords(), 1);
  assert.equal((await searchKnowledgeCandidates('Dữ liệu đang dùng')).length, 1);
});

test('restores an empty snapshot without leaving old records', async () => {
  const emptyBackup = await backupText();
  await putKnowledgeRecords([
    { id: 'old', question: 'Kiến thức cũ', answer: 'Cũ.' },
  ], { source: 'learned' });
  const staged = await stageKnowledgeRestore(new Blob([emptyBackup]));
  assert.equal(staged.records, 0);
  await commitStagedKnowledgeRestore(staged.restoreId);
  assert.equal(await countKnowledgeRecords(), 0);
});

test('restores more than one IndexedDB page atomically with bounded staging reads', async () => {
  const records = Array.from({ length: 2500 }, (_, index) => ({
    id: `restore-page-${index}`,
    question: `Câu hỏi phân trang khôi phục ${index}?`,
    answer: `Nội dung khôi phục theo lô ${index}.`,
  }));
  await putKnowledgeRecords(records, { source: 'learned' });
  const backup = await backupText();
  await putKnowledgeRecords([
    { id: 'after-snapshot', question: 'Dữ liệu phát sinh sau snapshot?', answer: 'Phải bị thay thế.' },
  ], { source: 'learned' });

  const staged = await stageKnowledgeRestore(new Blob([backup]), { batchSize: 1000 });
  assert.equal(staged.records, 2500);

  // A concurrent staged restore must remain isolated from this commit and cleanup.
  const database = await openKnowledgeDatabase();
  const otherRestore = database.transaction(['metadata', 'restoreStaging'], 'readwrite');
  otherRestore.objectStore('metadata').put({
    key: 'restore:restore-other-session',
    value: { restoreId: 'restore-other-session', state: 'staged', records: 1 },
    updatedAt: new Date().toISOString(),
  });
  otherRestore.objectStore('restoreStaging').put({
    restoreId: 'restore-other-session',
    source: 'learned',
    id: 'other-session-record',
    index: 0,
    record: {
      id: 'other-session-record',
      source: 'learned',
      question: 'Phiên khôi phục khác?',
      answer: 'Không được xử lý nhầm.',
    },
  });
  await transactionResult(otherRestore);

  await commitStagedKnowledgeRestore(staged.restoreId);

  const verifyOther = database.transaction('restoreStaging', 'readonly');
  const otherRow = await requestResult(verifyOther.objectStore('restoreStaging')
    .get(['restore-other-session', 'learned', 'other-session-record']));
  await transactionResult(verifyOther);
  assert.ok(otherRow, 'A separate restore session must remain staged');

  assert.equal(await countKnowledgeRecords(), 2500);
  assert.equal((await searchKnowledgeCandidates('Câu hỏi phân trang khôi phục 2499')).some((item) =>
    item.id === 'restore-page-2499'
  ), true);
  assert.equal((await searchKnowledgeCandidates('Dữ liệu phát sinh sau snapshot')).some((item) =>
    item.id === 'after-snapshot'
  ), false);
});

test('streams and restores version history and review proposals without dropping local history', async () => {
  await putKnowledgeRecords([
    { id: 'versioned', question: 'Câu hỏi phiên bản?', answer: 'Câu trả lời gốc.' },
  ], { source: 'learned' });
  await createKnowledgeReviewProposal({
    recordId: 'versioned',
    source: 'learned',
    proposedRecord: {
      id: 'versioned',
      question: 'Câu hỏi phiên bản?',
      answer: 'Câu trả lời đề xuất.',
    },
    similarity: 0.9,
  });
  const backup = await backupText();
  const parsedLines = backup.split('\n').filter(Boolean).map((line) => JSON.parse(line));
  assert.equal(parsedLines[0].version, 2);
  assert.equal(parsedLines.some((item) =>
    item.records?.some((record: { backupType?: string }) => record.backupType === 'knowledge-version')
  ), true);
  assert.equal(parsedLines.some((item) =>
    item.records?.some((record: { backupType?: string }) => record.backupType === 'knowledge-review')
  ), true);

  const database = await openKnowledgeDatabase();
  const clearHistory = database.transaction(['knowledgeVersions', 'knowledgeReviews'], 'readwrite');
  const clearHistoryDone = transactionResult(clearHistory);
  clearHistory.objectStore('knowledgeVersions').clear();
  clearHistory.objectStore('knowledgeReviews').clear();
  await clearHistoryDone;
  await putKnowledgeRecords([
    { id: 'local-only', question: 'Lịch sử chỉ có tại máy?', answer: 'Không bị xóa.' },
  ], { source: 'learned' });
  await createKnowledgeReviewProposal({
    recordId: 'local-only',
    source: 'learned',
    proposedRecord: {
      id: 'local-only',
      question: 'Lịch sử chỉ có tại máy?',
      answer: 'Đề xuất cục bộ.',
    },
    similarity: 0.9,
  });

  const staged = await stageKnowledgeRestore(new Blob([backup]));
  await commitStagedKnowledgeRestore(staged.restoreId);
  assert.equal((await getKnowledgeVersions('versioned', { source: 'learned' })).length, 1);
  assert.equal((await getKnowledgeVersions('local-only', { source: 'learned' })).length, 1);
  const proposals = await getKnowledgeReviewProposals({ status: 'pending_review' });
  assert.equal(proposals.length, 2);
  assert.ok(proposals.some((proposal: { recordId: string }) => proposal.recordId === 'local-only'));
});

test('atomically replaces selected sources from a staged snapshot and preserves other sources', async () => {
  await putKnowledgeRecords([
    { id: 'old', question: 'Kiến thức cũ', answer: 'Không nên còn.' },
  ], { source: 'learned' });
  await putKnowledgeRecords([
    { id: 'pack-entry', question: 'Kiến thức gói', answer: 'Được giữ nguyên.' },
  ], { source: 'pack' });
  await createKnowledgeReviewProposal({
    recordId: 'old',
    source: 'learned',
    proposedRecord: {
      id: 'old',
      question: 'Kiến thức cũ',
      answer: 'Đề xuất cũ.',
    },
    similarity: 0.9,
  });
  const history = {
    versions: await getKnowledgeVersions('old', { source: 'learned' }),
    reviews: await getKnowledgeReviewProposals({ status: 'pending_review' }),
  };
  const staged = await stageKnowledgeRecordsRestore({
    records: [{
      source: 'learned',
      id: 'replacement',
      question: 'Kiến thức mới',
      answer: 'Được khôi phục.',
    }],
    history,
  }, { batchSize: 1 });

  await commitStagedKnowledgeRestore(staged.restoreId, {
    replaceSources: ['learned'],
  });

  assert.equal((await searchKnowledgeCandidates('Kiến thức cũ'))
    .some((item) => item.id === 'old'), false);
  assert.equal((await searchKnowledgeCandidates('Kiến thức mới')).some((item) => item.id === 'replacement'), true);
  assert.equal((await searchKnowledgeCandidates('Kiến thức gói')).some((item) => item.id === 'pack-entry'), true);
  assert.equal((await getKnowledgeReviewProposals({ status: 'pending_review' })).length, 1);
});

test('rejects duplicate records during snapshot staging without changing active data', async () => {
  await putKnowledgeRecords([
    { id: 'active', question: 'Dữ liệu đang dùng', answer: 'Cần được giữ.' },
  ], { source: 'learned' });
  await assert.rejects(stageKnowledgeRecordsRestore({
    records: [
      { source: 'learned', id: 'duplicate', question: 'Câu hỏi A', answer: 'Trả lời A' },
      { source: 'learned', id: 'duplicate', question: 'Câu hỏi B', answer: 'Trả lời B' },
    ],
  }), /trùng/);
  assert.equal((await searchKnowledgeCandidates('Dữ liệu đang dùng')).length, 1);
});


test('cleans abandoned receiving sessions but preserves validated staged restores', async () => {
  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(
    ['metadata', 'restoreStaging'],
    'readwrite'
  );
  transaction.objectStore('metadata').put({
    key: 'restore:restore-abandoned',
    value: {
      restoreId: 'restore-abandoned',
      state: 'receiving',
      startedAt: new Date(Date.now() - 48 * 60 * 60 * 1000).toISOString(),
    },
    updatedAt: new Date().toISOString(),
  });
  transaction.objectStore('restoreStaging').put({
    restoreId: 'restore-abandoned',
    source: 'learned',
    id: 'orphan',
    index: 0,
    record: { id: 'orphan' },
  });
  transaction.objectStore('metadata').put({
    key: 'restore:cleanup:restore-committed',
    value: {
      restoreId: 'restore-committed',
      state: 'cleanup',
      completedAt: new Date().toISOString(),
    },
    updatedAt: new Date().toISOString(),
  });
  transaction.objectStore('restoreStaging').put({
    restoreId: 'restore-committed',
    source: 'learned',
    id: 'committed-orphan',
    index: 0,
    record: { id: 'committed-orphan' },
  });
  await transactionResult(transaction);

  assert.equal(await cleanupIncompleteKnowledgeRestores(), 2);
  const check = database.transaction(['metadata', 'restoreStaging'], 'readonly');
  const metadataRequest = requestResult(
    check.objectStore('metadata').get('restore:restore-abandoned')
  );
  const stagedRequest = requestResult(
    check.objectStore('restoreStaging').get(['restore-abandoned', 'learned', 'orphan'])
  );
  const cleanupMetadataRequest = requestResult(
    check.objectStore('metadata').get('restore:cleanup:restore-committed')
  );
  const committedStagingRequest = requestResult(
    check.objectStore('restoreStaging').get(['restore-committed', 'learned', 'committed-orphan'])
  );
  const [metadata, staged, cleanupMetadata, committedStaging] = await Promise.all([
    metadataRequest, stagedRequest, cleanupMetadataRequest, committedStagingRequest,
  ]);
  assert.equal(metadata, undefined);
  assert.equal(staged, undefined);
  assert.equal(cleanupMetadata, undefined);
  assert.equal(committedStaging, undefined);
});


test('keeps the active database unchanged when staging hits a quota error', async () => {
  await putKnowledgeRecords([
    { id: 'live', question: 'Dữ liệu đang hoạt động', answer: 'Phải được giữ nguyên.' },
  ], { source: 'learned' });
  const backup = await backupText();
  const prototype = IDBObjectStore.prototype;
  const originalPut = prototype.put;
  const originalAdd = prototype.add;
  const failStagingWrite = function (this: IDBObjectStore) {
    if (this.name === 'restoreStaging') {
      throw new DOMException('Simulated storage quota exceeded', 'QuotaExceededError');
    }
  };
  prototype.put = function (...args) {
    failStagingWrite.call(this);
    return originalPut.apply(this, args);
  };
  prototype.add = function (...args) {
    failStagingWrite.call(this);
    return originalAdd.apply(this, args);
  };
  try {
    await assert.rejects(
      stageKnowledgeRestore(new Blob([backup])),
      /quota|Quota/i
    );
  } finally {
    prototype.put = originalPut;
    prototype.add = originalAdd;
  }
  assert.equal(await countKnowledgeRecords(), 1);
  assert.equal((await searchKnowledgeCandidates('Dữ liệu đang hoạt động')).length, 1);
});


test('rolls back the active-store swap when the commit transaction is interrupted', async () => {
  await putKnowledgeRecords([
    { id: 'snapshot', question: 'Bản ghi snapshot', answer: 'Nội dung snapshot.' },
  ], { source: 'learned' });
  const backup = await backupText();
  const staged = await stageKnowledgeRestore(new Blob([backup]));
  await putKnowledgeRecords([
    { id: 'new-live', question: 'Bản ghi phát sinh', answer: 'Phải còn sau rollback.' },
  ], { source: 'learned' });

  const prototype = IDBObjectStore.prototype;
  const originalPut = prototype.put;
  prototype.put = function (...args) {
    const request = originalPut.apply(this, args);
    if (this.name === 'knowledge') {
      queueMicrotask(() => this.transaction.abort());
    }
    return request;
  };
  try {
    await assert.rejects(commitStagedKnowledgeRestore(staged.restoreId));
  } finally {
    prototype.put = originalPut;
  }
  assert.equal(await countKnowledgeRecords(), 2);
  assert.equal((await searchKnowledgeCandidates('Bản ghi phát sinh')).some((item) => item.id === 'new-live'), true);
});
});

describe("knowledgeDatabase.test.ts", () => {
beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('upgrades an existing version-one index without losing knowledge', async () => {
  await new Promise<void>((resolve, reject) => {
    const request = indexedDB.open(KNOWLEDGE_DB_NAME, 1);
    request.onupgradeneeded = () => {
      const store = request.result.createObjectStore(KNOWLEDGE_STORE, {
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
        id: 'legacy-indexed',
        source: 'learned',
        question: 'Kiến thức có từ phiên bản cũ',
        answer: 'Không bị mất sau khi nâng cấp.',
        normalizedQuestion: 'kien thuc co tu phien ban cu',
        normalizedAliases: [],
        tokens: ['kien', 'thuc', 'phien', 'ban', 'cu'],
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

  const database = await openKnowledgeDatabase();
  assert.equal(database.version, 15);
  for (const storeName of Object.values(GENERATION_STORE_NAMES)) {
    assert.equal(database.objectStoreNames.contains(storeName), true, `missing ${storeName}`);
  }
  assert.equal(database.transaction(KNOWLEDGE_STORE).objectStore(KNOWLEDGE_STORE)
    .indexNames.contains('normalizedQuestionSource'), true);
  assert.equal(database.transaction(KNOWLEDGE_STORE).objectStore(KNOWLEDGE_STORE)
    .indexNames.contains('normalizedQuestion'), false);

  const results = await searchKnowledgeCandidates('Kiến thức có từ phiên bản cũ');
  assert.equal(results.some((record) => record.id === 'legacy-indexed'), true);
  const accentlessResults = await searchKnowledgeCandidates('Kien thuc co tu phien ban cu');
  assert.equal(accentlessResults.some((record) => record.id === 'legacy-indexed'), true);
  const page = await getKnowledgePage({
    source: 'learned',
    query: 'Kien thuc co tu phien ban cu',
    limit: 1,
  });
  assert.equal(page.records[0].question, 'Kiến thức có từ phiên bản cũ');
  const versions = await getKnowledgeVersions('legacy-indexed');
  assert.equal(versions.length, 1);
  assert.equal(versions[0].versionId, 'baseline-v11');
  assert.equal(versions[0].content.answer, 'Không bị mất sau khi nâng cấp.');
});

test('legacy mutation APIs respect the durable write barrier and advance the source revision', async () => {
  const database = await openKnowledgeDatabase();
  const barrier = await acquireLegacyKnowledgeWriteBarrier(database);
  try {
    await assert.rejects(
      putKnowledgeRecord({
        id: 'blocked-by-migration',
        question: 'Không được ghi khi migration đang chạy',
        answer: 'Ghi phải bị chặn.',
      }, { source: 'learned' }),
      /writes are paused/i,
    );
  } finally {
    await releaseLegacyKnowledgeWriteBarrier(database, barrier);
  }

  const before = await getLegacyKnowledgeWriteRevision(database);
  await putKnowledgeRecord({
    id: 'revision-tracked-write',
    question: 'Ghi legacy sau migration',
    answer: 'Revision phải tăng cùng transaction.',
  }, { source: 'learned' });
  const after = await getLegacyKnowledgeWriteRevision(database);
  assert.equal(after, before + 1);
});

test('rejects writes to reserved lifecycle metadata keys', async () => {
  const database = await openKnowledgeDatabase();
  const barrier = await acquireLegacyKnowledgeWriteBarrier(database);
  try {
    await assert.rejects(
      setKnowledgeMetadata(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, null),
      /reserved for database lifecycle management/i,
    );
    await assert.rejects(
      putKnowledgeRecord({
        id: 'reserved-key-barrier-check',
        question: 'Barrier vẫn phải chặn writer',
        answer: 'Setter không được phép xóa lease.',
      }, { source: 'learned' }),
      /writes are paused/i,
    );
  } finally {
    await releaseLegacyKnowledgeWriteBarrier(database, barrier);
  }

  await assert.rejects(
    setKnowledgeMetadata(LEGACY_KNOWLEDGE_WRITE_REVISION_KEY, 0),
    /reserved for database lifecycle management/i,
  );
  await assert.rejects(
    setKnowledgeMetadata(GENERATION_ACTIVE_POINTER_KEY, null),
    /reserved for database lifecycle management/i,
  );
  assert.equal(await getKnowledgeMetadata(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY), undefined);
  assert.equal(await getKnowledgeMetadata(LEGACY_KNOWLEDGE_WRITE_REVISION_KEY), undefined);
  assert.equal(await getKnowledgeMetadata(GENERATION_ACTIVE_POINTER_KEY), undefined);
});

test('legacy write barrier blocks every guarded legacy writer entry point', async () => {
  const database = await openKnowledgeDatabase();
  const seed = await putKnowledgeRecord({
    id: 'barrier-matrix-seed',
    question: 'Barrier matrix seed question',
    answer: 'Seed content for guarded writer tests.',
  }, { source: 'learned' });
  const proposal = await createKnowledgeReviewProposal({
    recordId: seed.id,
    source: 'learned',
    proposedRecord: { ...seed, answer: 'Proposed content.' },
    similarity: 0.9,
  });
  const versions = await getKnowledgeVersions(seed.id, { source: 'learned' });
  const staged = await stageKnowledgeRecordsRestore({ records: [] });
  const token = await acquireLegacyKnowledgeWriteBarrier(database);

  const writers: Array<[string, () => Promise<unknown>]> = [
    ['putKnowledgeRecords', () => putKnowledgeRecords([{
      id: 'barrier-matrix-bulk',
      question: 'Bulk writer',
      answer: 'Must be blocked.',
    }], { source: 'learned' })],
    ['putKnowledgeRecord', () => putKnowledgeRecord({
      id: 'barrier-matrix-single',
      question: 'Single writer',
      answer: 'Must be blocked.',
    }, { source: 'learned' })],
    ['mergeKnowledgeHistory', () => mergeKnowledgeHistory({
      versions,
      reviews: [proposal],
    })],
    ['createKnowledgeReviewProposal', () => createKnowledgeReviewProposal({
      recordId: seed.id,
      source: 'learned',
      proposedRecord: { ...seed, answer: 'Another proposal.' },
    })],
    ['resolveKnowledgeReviewProposal', () => resolveKnowledgeReviewProposal(proposal.proposalId, 'reject')],
    ['deleteKnowledgeRecord', () => deleteKnowledgeRecord(seed.id, { source: 'learned' })],
    ['replaceKnowledgeSource', () => replaceKnowledgeSource('learned', [])],
    ['replaceKnowledgePack', () => replaceKnowledgePack('barrier-matrix', [])],
    ['removeKnowledgePack', () => removeKnowledgePack('barrier-matrix')],
    ['clearPretrainedEmbeddingIndex', () => clearPretrainedEmbeddingIndex({ batchSize: 1 })],
    ['commitStagedKnowledgeRestore', () => commitStagedKnowledgeRestore(staged.restoreId)],
  ];

  try {
    for (const [name, writer] of writers) {
      await assert.rejects(writer(), /writes are paused/i, `${name} bypassed the legacy write barrier.`);
    }
  } finally {
    await releaseLegacyKnowledgeWriteBarrier(database, token);
  }

  // Complete the empty staging session after releasing the barrier.
  await commitStagedKnowledgeRestore(staged.restoreId, { replaceSources: [] });
  assert.equal((await getKnowledgeRecordsByIds([seed.id], { source: 'learned' }))[0].answer,
    'Seed content for guarded writer tests.');
});

test('keeps previous knowledge versions when a record is updated or deleted', async () => {
  await putKnowledgeRecord({
    id: 'versioned-entry',
    question: 'Câu hỏi phiên bản',
    answer: 'Nội dung cũ.',
  }, { source: 'learned' });
  await putKnowledgeRecord({
    id: 'versioned-entry',
    question: 'Câu hỏi phiên bản',
    answer: 'Nội dung mới.',
  }, { source: 'learned' });

  const updatedVersions = await getKnowledgeVersions('versioned-entry');
  assert.equal(updatedVersions.length, 2);
  assert.equal(updatedVersions[0].content.answer, 'Nội dung cũ.');
  assert.equal(updatedVersions[0].status, 'superseded');
  assert.ok(
    Date.parse(updatedVersions[1].recordedAt) > Date.parse(updatedVersions[0].recordedAt),
    'Các phiên bản được ghi liên tiếp phải có thứ tự thời gian ổn định.'
  );
  assert.equal(updatedVersions[1].content.answer, 'Nội dung mới.');
  assert.equal(updatedVersions[1].status, 'active');

  await deleteKnowledgeRecord('versioned-entry', { source: 'learned' });
  const afterDelete = await getKnowledgeVersions('versioned-entry');
  assert.equal(afterDelete.length, 2);
  assert.ok(afterDelete.every((version: { status: string }) => version.status === 'superseded'));
});

test('merges imported history without overwriting existing versions or review decisions', async () => {
  await putKnowledgeRecord({
    id: 'merge-history',
    question: 'Câu hỏi lịch sử?',
    answer: 'Nội dung gốc.',
  }, { source: 'learned' });
  const proposal = await createKnowledgeReviewProposal({
    recordId: 'merge-history',
    source: 'learned',
    proposedRecord: {
      id: 'merge-history',
      question: 'Câu hỏi lịch sử?',
      answer: 'Nội dung đề xuất.',
    },
    similarity: 0.9,
  });
  await resolveKnowledgeReviewProposal(proposal.proposalId, 'reject');
  await putKnowledgeRecord({
    id: 'merge-history',
    question: 'Câu hỏi lịch sử?',
    answer: 'Nội dung mới.',
  }, { source: 'learned' });
  const importedVersions = await getKnowledgeVersions('merge-history');
  const importedProposal = { ...proposal, status: 'pending_review' };

  await mergeKnowledgeHistory({ versions: importedVersions, reviews: [importedProposal] });
  const reviews = await getKnowledgeReviewProposals({ status: 'rejected' });
  assert.equal(reviews.length, 1);
  assert.equal(reviews[0].proposalId, proposal.proposalId);

  const firstVersionPage = await getKnowledgeVersionPage({ limit: 1 });
  assert.equal(firstVersionPage.records.length, 1);
  if (firstVersionPage.hasMore) {
    const nextVersionPage = await getKnowledgeVersionPage({
      afterKey: firstVersionPage.nextCursor,
      limit: 1,
    });
    assert.notEqual(nextVersionPage.records[0].versionId, firstVersionPage.records[0].versionId);
  }
  const reviewPage = await getKnowledgeReviewPage({ limit: 1 });
  assert.equal(reviewPage.records.length, 1);

  await assert.rejects(mergeKnowledgeHistory({
    versions: [{
      ...importedVersions[0],
      content: { ...importedVersions[0].content, answer: 'Không được phép ghi đè.' },
    }],
    reviews: [],
  }));
  assert.equal((await getKnowledgeVersions('merge-history'))[0].content.answer, 'Nội dung gốc.');
});

test('builds source-scoped token postings for keyset text filtering', async () => {
  await putKnowledgeRecord({
    id: 'source-token-record',
    question: 'Tìm kiếm chỉ mục văn bản',
    answer: 'Dùng danh sách posting theo nguồn và token.',
  }, { source: 'learned' });

  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  assert.equal(store.indexNames.contains('sourceTokenIds'), true);
  const record = await new Promise<{ sourceTokenIds: string[] }>((resolve, reject) => {
    const request = store.get(['learned', 'source-token-record']);
    request.onsuccess = () => resolve(request.result as { sourceTokenIds: string[] });
    request.onerror = () => reject(request.error);
  });
  assert.ok(record.sourceTokenIds.includes('learned|dùng|source-token-record'));
});

test('persists migration metadata independently from knowledge records', async () => {
  assert.equal(await getKnowledgeMetadata('legacy-learned-migration-v1'), undefined);
  await setKnowledgeMetadata('legacy-learned-migration-v1', {
    completed: true,
    imported: 12,
  });
  assert.deepEqual(
    await getKnowledgeMetadata('legacy-learned-migration-v1'),
    { completed: true, imported: 12 }
  );
  assert.equal(await countKnowledgeRecords(), 0);
});

test('removes pretrained vectors and metadata without deleting knowledge or offline indexes', async () => {
  await putKnowledgeRecord({
    id: 'pretrained-remove',
    question: 'Câu hỏi cần giữ lại',
    answer: 'Câu trả lời cần giữ lại.',
  }, { source: 'learned' });

  const database = await openKnowledgeDatabase();
  await new Promise<void>((resolve, reject) => {
    const transaction = database.transaction(KNOWLEDGE_STORE, 'readwrite');
    const store = transaction.objectStore(KNOWLEDGE_STORE);
    const request = store.get(['learned', 'pretrained-remove']);
    request.onsuccess = () => {
      store.put({
        ...request.result,
        pretrainedEmbedding: new Int8Array([1, 2, 3]),
        pretrainedVectorKeys: ['1:+', '2:+'],
        pretrainedEmbeddingVersion: 1,
      });
    };
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error);
    transaction.onerror = () => reject(transaction.error);
  });
  await setKnowledgeMetadata('pretrained-embedding-v1', { ready: true, indexed: 1 });

  assert.deepEqual(await clearPretrainedEmbeddingIndex({ batchSize: 1 }), {
    processed: 1,
    total: 1,
  });

  const page = await getKnowledgePage({ source: 'learned', limit: 1 });
  assert.equal(page.records[0].answer, 'Câu trả lời cần giữ lại.');
  assert.equal('pretrainedEmbedding' in page.records[0], false);
  assert.equal('pretrainedVectorKeys' in page.records[0], false);
  assert.ok(page.records[0].vectorKeys.length > 0);
  assert.equal(await getKnowledgeMetadata('pretrained-embedding-v1'), undefined);
});

test('merges embedding fields only into the latest record with matching embedding input', () => {
  const snapshot = {
    id: 'embedding-race',
    source: 'learned',
    question: 'Câu hỏi ban đầu',
    answer: 'Nội dung ban đầu',
    aliases: ['bí danh'],
    keywords: ['từ khóa'],
    updatedAt: '2026-01-01T00:00:00.000Z',
  };
  const vectorFields = {
    pretrainedEmbedding: new Int8Array([1, 2, 3]),
    pretrainedVectorKeys: ['1:+'],
    pretrainedEmbeddingVersion: 1,
  };

  const changed = {
    ...snapshot,
    answer: 'Nội dung mới do tab khác cập nhật',
    updatedAt: '2026-01-02T00:00:00.000Z',
  };
  assert.equal(
    mergePretrainedEmbeddingIntoCurrentRecord(changed, snapshot, vectorFields),
    null,
    'A vector computed from stale text must not overwrite a newer record.',
  );

  const latest = { ...snapshot, notes: 'Metadata mới của tab khác' };
  const merged = mergePretrainedEmbeddingIntoCurrentRecord(latest, snapshot, vectorFields);
  assert.equal(merged.answer, latest.answer);
  assert.equal(merged.notes, latest.notes);
  assert.equal(merged.pretrainedEmbeddingVersion, 1);
  assert.deepEqual([...merged.pretrainedEmbedding], [1, 2, 3]);
});

test('normalizes a knowledge record without requiring extracted keywords', () => {
  const record = normalizeKnowledgeRecord({
    id: 'short-question',
    question: 'Câu hỏi ngắn?',
    answer: 'Câu trả lời.',
    keywords: [],
  }, 'learned');

  assert.equal(record.normalizedQuestion, 'câu hỏi ngắn');
  assert.deepEqual(record.keywords, []);
  assert.equal(record.status, 'approved');
  assert.equal(record.source, 'learned');
});

test('imports legacy records that only contain keywords and answers', async () => {
  await putKnowledgeRecords([{
    id: 'legacy-language',
    keywords: ['học ngôn ngữ', 'từ vựng'],
    answer: 'Luyện từ vựng theo ngữ cảnh và ôn tập đều đặn.',
  }], { source: 'bundled' });

  const results = await searchKnowledgeCandidates('học ngôn ngữ');
  assert.equal(results.length, 1);
  assert.equal(results[0].id, 'legacy-language');
  assert.equal(results[0].question, 'học ngôn ngữ từ vựng');
});

test('keeps draft, rejected, and archived knowledge out of published search', async () => {
  await putKnowledgeRecords([
    { id: 'draft', question: 'Bản nháp kiến thức', answer: 'Nội dung nháp', status: 'draft' },
    { id: 'rejected', question: 'Kiến thức bị từ chối', answer: 'Nội dung bị từ chối', status: 'rejected' },
    { id: 'published', question: 'Kiến thức đã duyệt', answer: 'Nội dung đã duyệt', status: 'approved' },
  ], { source: 'pack' });

  const draft = await searchKnowledgeCandidates('Bản nháp kiến thức');
  const rejected = await searchKnowledgeCandidates('Kiến thức bị từ chối');
  const published = await searchKnowledgeCandidates('Kiến thức đã duyệt');
  assert.equal(draft.some((record) => record.id === 'draft'), false);
  assert.equal(rejected.some((record) => record.id === 'rejected'), false);
  assert.equal(published.some((record) => record.id === 'published'), true);
});

test('filters text with source-scoped keyset postings and returns stable pages', async () => {
  await putKnowledgeRecords(Array.from({ length: 620 }, (_, index) => ({
    id: `page-${String(index).padStart(4, '0')}`,
    question: `Nội dung chung về kỹ năng học tập số ${index}`,
    answer: index % 3 === 0
      ? 'Kế hoạch học tập ưu tiên thực hành.'
      : 'Nội dung kiểm thử không chứa cụm từ mục tiêu.',
  })), { source: 'learned', batchSize: 100 });

  const first = await getKnowledgePage({
    source: 'learned',
    query: 'ưu tiên thực hành',
    limit: 10,
  });
  assert.equal(first.records.length, 10);
  assert.equal(first.hasMore, true);
  assert.ok(first.nextCursor);

  const second = await getKnowledgePage({
    source: 'learned',
    query: 'ưu tiên thực hành',
    limit: 10,
    afterId: first.nextCursor,
  });
  assert.equal(second.records.length, 10);
  assert.notEqual(second.records[0].id, first.records[0].id);
  assert.ok(second.records.every((record) => record.id > first.nextCursor));
  assert.equal(first.records.some((record) => !record.answer.includes('ưu tiên thực hành')), false);
});

test('stores and retrieves records by exact question, aliases, and indexed tokens', async () => {
  await putKnowledgeRecords([
    {
      id: 'greeting',
      question: 'Xin chào',
      aliases: ['Chào bạn'],
      answer: 'Xin chào! Mình có thể giúp gì?',
    },
    {
      id: 'language-learning',
      question: 'Học một ngôn ngữ mới như thế nào?',
      answer: 'Luyện tập từng bước và ôn lại kiến thức.',
      categoryId: 'learning-skills',
    },
  ], { source: 'pack', batchSize: 1 });

  const exact = await searchKnowledgeCandidates('XIN CHÀO!');
  assert.equal(exact.length, 1);
  assert.equal(exact[0].id, 'greeting');

  const alias = await searchKnowledgeCandidates('Chào bạn');
  assert.equal(alias.some((item) => item.id === 'greeting'), true);

  const token = await searchKnowledgeCandidates('ngôn ngữ mới');
  assert.equal(token.some((item) => item.id === 'language-learning'), true);
  assert.equal(await countKnowledgeRecords(), 2);
});

test('ranks exact and high-coverage candidates before unrelated higher-priority sources', async () => {
  await putKnowledgeRecord({
    id: 'learned-general',
    question: 'Giao tiếp hiệu quả',
    answer: 'Kiến thức học tổng quát.',
  }, { source: 'learned' });
  await putKnowledgeRecord({
    id: 'pack-exact',
    question: 'Kỹ năng giao tiếp hiệu quả trong công việc',
    answer: 'Kiến thức đã biên tập phù hợp chính xác.',
  }, { source: 'pack' });

  const results = await searchKnowledgeCandidates(
    'Kỹ năng giao tiếp hiệu quả trong công việc'
  );
  assert.equal(results[0].id, 'pack-exact');
  assert.equal(results.some((record) => record.id === 'learned-general'), true);
});

test('replaces one source atomically and preserves other knowledge sources', async () => {
  await replaceKnowledgeSource('bundled', [
    { id: 'base-1', question: 'Câu hỏi gốc', answer: 'Trả lời gốc' },
  ]);
  await replaceKnowledgeSource('learned', [
    { id: 'learned-1', question: 'Câu hỏi học', answer: 'Trả lời học' },
  ]);
  await replaceKnowledgeSource('bundled', [
    { id: 'base-2', question: 'Câu hỏi mới', answer: 'Trả lời mới' },
  ]);

  assert.equal(await countKnowledgeRecords(), 2);
  const candidates = await searchKnowledgeCandidates('câu hỏi');
  assert.deepEqual(new Set(candidates.map((item) => item.id)), new Set(['base-2', 'learned-1']));
});

test('retrieves learned exact matches even when bundled records exceed the per-source limit', async () => {
  const bundled = Array.from({ length: 150 }, (_, index) => ({
    id: `bundled-${String(index).padStart(3, '0')}`,
    question: 'Cách giao tiếp trong cuộc họp',
    answer: `Câu trả lời gốc ${index}`,
  }));
  await replaceKnowledgeSource('bundled', bundled);
  await replaceKnowledgeSource('learned', [
    {
      id: 'user-meeting-answer',
      question: 'Cách giao tiếp trong cuộc họp',
      answer: 'Lắng nghe, trình bày rõ ý và tôn trọng lượt nói.',
    },
  ]);

  const results = await searchKnowledgeCandidates('Cách giao tiếp trong cuộc họp');
  assert.equal(
    results.some((record) => record.source === 'learned' &&
      record.answer === 'Lắng nghe, trình bày rõ ý và tôn trọng lượt nói.'),
    true
  );
});

test('replaces and removes one installed pack without affecting other packs', async () => {
  await replaceKnowledgePack('communication.vi', [
    { id: 'greeting', title: 'Chào hỏi', content: 'Chào hỏi phù hợp hoàn cảnh.' },
  ]);
  await replaceKnowledgePack('general.vi', [
    { id: 'gravity', title: 'Trọng lực', content: 'Trọng lực là lực hút giữa các vật có khối lượng.' },
  ]);

  await replaceKnowledgePack('communication.vi', [
    { id: 'listening', title: 'Lắng nghe chủ động', content: 'Tập trung vào người nói và xác nhận điều đã hiểu.' },
  ]);

  const communication = await searchKnowledgeCandidates('Lắng nghe chủ động');
  const oldGreeting = await searchKnowledgeCandidates('Chào hỏi');
  const general = await searchKnowledgeCandidates('Trọng lực');

  assert.equal(communication.some((record) => record.id === 'communication.vi:listening'), true);
  assert.equal(oldGreeting.some((record) => record.id === 'communication.vi:greeting'), false);
  assert.equal(general.some((record) => record.id === 'general.vi:gravity'), true);
  assert.equal(await removeKnowledgePack('communication.vi'), true);
  assert.equal((await searchKnowledgeCandidates('Lắng nghe chủ động')).length, 0);
  assert.equal((await searchKnowledgeCandidates('Trọng lực')).length, 1);
});

test('keeps same IDs when question scopes differ across knowledge sources', async () => {
  await replaceKnowledgeSource('bundled', [
    { id: 'shared-id', question: 'Cách chào hỏi lịch sự', answer: 'Chào hỏi phù hợp hoàn cảnh.' },
  ]);
  await replaceKnowledgeSource('learned', [
    { id: 'shared-id', question: 'Cách xử lý khi bị mất ví', answer: 'Khóa thẻ và liên hệ đơn vị phát hành.' },
  ]);

  const greeting = await searchKnowledgeCandidates('Cách chào hỏi lịch sự');
  const lostWallet = await searchKnowledgeCandidates('Cách xử lý khi bị mất ví');

  assert.equal(greeting.some((record) => record.answer === 'Chào hỏi phù hợp hoàn cảnh.'), true);
  assert.equal(lostWallet.some((record) => record.answer === 'Khóa thẻ và liên hệ đơn vị phát hành.'), true);
  assert.equal(await countKnowledgeRecords(), 2);
});

test('writes, updates, and deletes one learned record without replacing its source', async () => {
  await putKnowledgeRecords([
    { id: 'keep-a', question: 'Câu hỏi A', answer: 'Trả lời A' },
    { id: 'keep-b', question: 'Câu hỏi B', answer: 'Trả lời B' },
  ], { source: 'learned' });

  await putKnowledgeRecord({
    id: 'keep-a',
    question: 'Câu hỏi A đã sửa',
    answer: 'Trả lời A mới',
  }, { source: 'learned' });

  const updated = await searchKnowledgeCandidates('Câu hỏi A đã sửa');
  assert.equal(updated.some((record) => record.answer === 'Trả lời A mới'), true);

  await deleteKnowledgeRecord('keep-a', { source: 'learned' });
  const remaining = await getKnowledgePage({ source: 'learned', limit: 10 });
  assert.deepEqual(remaining.records.map((record) => record.id), ['keep-b']);
});

test('isolates incremental writes and deletes by source when IDs are identical', async () => {
  await putKnowledgeRecord({
    id: 'shared',
    question: 'Câu hỏi nguồn learned',
    answer: 'Đáp án learned',
  }, { source: 'learned' });
  await putKnowledgeRecord({
    id: 'shared',
    question: 'Câu hỏi nguồn custom',
    answer: 'Đáp án custom',
  }, { source: 'custom' });

  await deleteKnowledgeRecord('shared', { source: 'custom' });

  const learned = await getKnowledgePage({ source: 'learned', limit: 10 });
  const custom = await getKnowledgePage({ source: 'custom', limit: 10 });
  assert.equal(learned.records.length, 1);
  assert.equal(learned.records[0].answer, 'Đáp án learned');
  assert.equal(custom.records.length, 0);
});

test('uses keyset cursors to page through large sources without offset scans', async () => {
  await putKnowledgeRecords(Array.from({ length: 37 }, (_, index) => ({
    id: `learned-${String(index).padStart(2, '0')}`,
    question: `Câu hỏi số ${index}`,
    answer: 'Nội dung kiến thức.',
  })), { source: 'learned', batchSize: 10 });

  const first = await getKnowledgePage({ source: 'learned', limit: 10 });
  const second = await getKnowledgePage({
    source: 'learned',
    afterId: first.nextCursor,
    limit: 10,
  });
  const third = await getKnowledgePage({
    source: 'learned',
    afterId: second.nextCursor,
    limit: 10,
  });

  assert.equal(first.records.length, 10);
  assert.equal(first.hasMore, true);
  assert.equal(second.records.length, 10);
  assert.equal(second.records[0].id, 'learned-10');
  assert.equal(third.records[0].id, 'learned-20');
  assert.equal(new Set([
    ...first.records,
    ...second.records,
    ...third.records,
  ].map((record) => record.id)).size, 30);
  assert.equal(third.hasMore, true);

  const finalPage = await getKnowledgePage({
    source: 'learned',
    afterId: third.nextCursor,
    limit: 10,
  });
  assert.equal(finalPage.records.length, 7);
  assert.equal(finalPage.hasMore, false);
  assert.equal(finalPage.nextCursor, null);
});

test('lists knowledge in bounded pages and filters without returning the whole store', async () => {
  await putKnowledgeRecords(Array.from({ length: 37 }, (_, index) => ({
    id: `learned-${String(index).padStart(2, '0')}`,
    question: `Câu hỏi số ${index}`,
    answer: index % 2 === 0 ? 'Chủ đề giao tiếp' : 'Chủ đề tổng quát',
  })), { source: 'learned', batchSize: 7 });

  const firstPage = await listKnowledgeRecords({ source: 'learned', offset: 0, limit: 10 });
  const secondPage = await listKnowledgeRecords({ source: 'learned', offset: 10, limit: 10 });
  const filtered = await listKnowledgeRecords({
    source: 'learned',
    offset: 0,
    limit: 5,
    query: 'giao tiếp',
  });

  assert.equal(firstPage.records.length, 10);
  assert.equal(firstPage.total, 37);
  assert.equal(firstPage.hasMore, true);
  assert.equal(secondPage.records.length, 10);
  assert.notEqual(firstPage.records[0].id, secondPage.records[0].id);
  assert.equal(filtered.total, 19);
  assert.equal(filtered.records.length, 5);
});

test('resumes interrupted bulk imports without overwriting records changed after the first batch', async () => {
  const database = await openKnowledgeDatabase();
  let barrierToken: { ownerId: string, leaseMs: number } | null = null;
  let interrupted = false;
  const records = [
    { id: 'resume-a', question: 'Bulk import A', answer: 'Original A' },
    { id: 'resume-b', question: 'Bulk import B', answer: 'Original B' },
    { id: 'resume-c', question: 'Bulk import C', answer: 'Original C' },
  ];

  try {
    await assert.rejects(
      putKnowledgeRecords(records, {
        source: 'learned',
        batchSize: 1,
        conflictPolicy: 'skip',
        onProgress: async (progress) => {
          if (!interrupted && progress.batchesCompleted === 1) {
            interrupted = true;
            barrierToken = await acquireLegacyKnowledgeWriteBarrier(database);
          }
        },
      }),
      /writes are paused/i,
    );
    assert.equal(interrupted, true);
  } finally {
    if (barrierToken) await releaseLegacyKnowledgeWriteBarrier(database, barrierToken);
  }

  await putKnowledgeRecord({
    id: 'resume-a',
    question: 'Bulk import A',
    answer: 'Newer content saved after interruption.',
  }, { source: 'learned' });

  const resumed = await putKnowledgeRecords(records, {
    source: 'learned',
    batchSize: 1,
    conflictPolicy: 'skip',
  });
  assert.deepEqual(resumed, { written: 2, skipped: 1, batches: 3 });

  const imported = await getKnowledgeRecordsByIds(
    records.map((record) => record.id),
    { source: 'learned' },
  );
  assert.equal(imported.find((record) => record.id === 'resume-a')?.answer,
    'Newer content saved after interruption.');
  assert.equal(imported.length, 3);
  assert.equal(imported.find((record) => record.id === 'resume-b')?.answer, 'Original B');
  assert.equal(imported.find((record) => record.id === 'resume-c')?.answer, 'Original C');
});

test('rejects invalid records before writing any data', async () => {
  await assert.rejects(
    putKnowledgeRecords([
      { id: 'valid', question: 'Câu hỏi', answer: 'Trả lời' },
      { id: '', question: 'Sai', answer: 'Không hợp lệ' },
    ]),
    /ID không được để trống/
  );
  assert.equal(await countKnowledgeRecords(), 0);
  await assert.rejects(
    putKnowledgeRecords([{ id: '   ', question: 'Không có ID', answer: 'Không hợp lệ' }]),
    /ID không được để trống/
  );
});

test('prefers learned overrides when multiple sources share an ID', async () => {
  await replaceKnowledgeSource('bundled', [
    { id: 'same-id', question: 'Câu hỏi', answer: 'Trả lời gốc' },
  ]);
  await replaceKnowledgeSource('learned', [
    { id: 'same-id', question: 'Câu hỏi', answer: 'Trả lời đã học' },
  ]);

  const candidates = await searchKnowledgeCandidates('Câu hỏi');
  assert.equal(candidates.length, 1);
  assert.equal(candidates[0].answer, 'Trả lời đã học');
});

test('limits indexed duplicate candidates to the requested knowledge source', async () => {
  await putKnowledgeRecord({
    id: 'shared',
    question: 'Chính sách nghỉ phép',
    answer: 'Bản tùy chỉnh.',
  }, { source: 'custom' });
  await putKnowledgeRecord({
    id: 'shared',
    question: 'Chính sách nghỉ phép',
    answer: 'Bản đã học.',
  }, { source: 'learned' });

  const candidates = await searchKnowledgeCandidates('Chính sách nghỉ phép', {
    source: 'learned',
  });

  assert.deepEqual(candidates.map(({ source, id, answer }) => ({ source, id, answer })), [
    { source: 'learned', id: 'shared', answer: 'Bản đã học.' },
  ]);
});


test('paginates by stable source-scoped ID cursor without duplicates or skipped records', async () => {
  await putKnowledgeRecords([
    { id: 'a', question: 'Kiến thức A', answer: 'Nội dung A' },
    { id: 'b', question: 'Kiến thức B', answer: 'Nội dung B' },
    { id: 'c', question: 'Kiến thức C', answer: 'Nội dung C' },
    { id: 'd', question: 'Kiến thức D', answer: 'Nội dung D' },
  ], { source: 'learned' });
  await putKnowledgeRecord({
    id: 'a', question: 'Kho tùy chỉnh A', answer: 'Nguồn khác.',
  }, { source: 'custom' });

  const first = await getKnowledgePage({ source: 'learned', limit: 2 });
  const second = await getKnowledgePage({
    source: 'learned', afterId: first.nextCursor, limit: 2,
  });

  assert.deepEqual(first.records.map(({ id }) => id), ['a', 'b']);
  assert.equal(first.hasMore, true);
  assert.equal(first.nextCursor, 'b');
  assert.deepEqual(second.records.map(({ id }) => id), ['c', 'd']);
  assert.equal(second.hasMore, false);
  assert.equal(second.nextCursor, null);
});

test('continues pagination across non-matching records and filters by normalized query', async () => {
  await putKnowledgeRecords([
    { id: 'a', question: 'Nội dung không liên quan', answer: 'Khác.' },
    { id: 'b', question: 'Tư duy giải quyết vấn đề', answer: 'Phân tích từng bước.' },
    { id: 'c', question: 'Cũng không liên quan', answer: 'Khác.' },
    { id: 'd', question: 'Tư duy giải quyết vấn đề khi thiếu dữ kiện', answer: 'Kiểm tra giả định.' },
  ], { source: 'learned' });

  const first = await getKnowledgePage({
    source: 'learned', query: 'TƯ DUY GIẢI QUYẾT VẤN ĐỀ', limit: 1,
  });
  const second = await getKnowledgePage({
    source: 'learned', query: 'tu duy giai quyet van',
    afterId: first.nextCursor, limit: 1,
  });

  assert.deepEqual(first.records.map(({ id }) => id), ['b']);
  assert.equal(first.hasMore, true);
  assert.deepEqual(second.records.map(({ id }) => id), ['d']);
  assert.equal(second.hasMore, false);
});

test('rejects invalid page cursors and page sizes', async () => {
  await assert.rejects(
    getKnowledgePage({ source: 'learned', afterId: '' as any }),
    /Con trỏ phân trang/
  );
  await assert.rejects(
    getKnowledgePage({ source: 'learned', limit: 201 }),
    /Kích thước trang/
  );
});


test('uses the token index for answer-text search and stable filtered pagination', async () => {
  await putKnowledgeRecords([
    { id: 'a', question: 'Câu hỏi thứ nhất', answer: 'Nội dung về phanh ABS an toàn.' },
    { id: 'b', question: 'Câu hỏi thứ hai', answer: 'Nội dung không liên quan.' },
    { id: 'c', question: 'Câu hỏi thứ ba', answer: 'Phanh ABS giúp kiểm soát xe.' },
  ], { source: 'learned' });

  const first = await getKnowledgePage({
    source: 'learned',
    query: 'phanh ABS',
    limit: 1,
  });
  const second = await getKnowledgePage({
    source: 'learned',
    query: 'phanh ABS',
    afterId: first.nextCursor,
    limit: 1,
  });

  assert.deepEqual(first.records.map((record) => record.id), ['a']);
  assert.equal(first.hasMore, true);
  assert.deepEqual(second.records.map((record) => record.id), ['c']);
  assert.equal(second.hasMore, false);
});


test('performs local offline vector similarity retrieval from the indexed vector-key postings', async () => {
  await putKnowledgeRecords([
    { id: 'language', question: 'Học ngôn ngữ qua thực hành', answer: 'Luyện nghe, nói, đọc và viết đều đặn.' },
    { id: 'weather', question: 'Dự báo thời tiết ngày mai', answer: 'Trời có thể có mưa.' },
  ], { source: 'learned' });

  const results = await searchKnowledgeVectors('học ngôn ngữ qua thực hành', {
    limit: 10,
    minScore: -1,
  });
  assert.equal(results.length > 0, true);
  assert.equal(results[0].record.id, 'language');
  assert.equal(results[0].score > 0, true);
});
});

describe("customKnowledgeRepository.test.ts", () => {
beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('migrates legacy custom entries once and preserves existing IndexedDB records', async () => {
  const legacyEntries = [
    { id: 'custom-a', keywords: ['câu hỏi A'], answer: 'Trả lời A' },
    { id: 'custom-b', keywords: ['câu hỏi B'], answer: 'Trả lời B' },
  ];

  assert.equal(await initializeCustomKnowledgeRepository({
    legacyEntries,
    baseSignature: 'base-v1',
  }), 2);

  await initializeCustomKnowledgeRepository({
    legacyEntries: [{ id: 'later', keywords: ['không nhập lại'], answer: 'không nhập' }],
    baseSignature: 'base-v2',
  });

  const records = await getAllCustomKnowledge();
  assert.deepEqual(records.map((record) => record.id), ['custom-a', 'custom-b']);
  assert.equal(records[0].answer, 'Trả lời A');
});

test('supports paginated reads and replacing custom knowledge', async () => {
  await initializeCustomKnowledgeRepository({ legacyEntries: [] });
  await replaceAllCustomKnowledge(Array.from({ length: 225 }, (_, index) => ({
    id: `custom-${String(index).padStart(3, '0')}`,
    question: `Câu hỏi tùy chỉnh ${index}`,
    keywords: [`câu hỏi tùy chỉnh ${index}`],
    answer: `Câu trả lời ${index}`,
  })));

  const first = await getCustomKnowledgePage({ limit: 100 });
  const second = await getCustomKnowledgePage({
    afterId: first.nextCursor,
    limit: 100,
  });

  assert.equal(await getCustomKnowledgeCount(), 225);
  assert.equal(first.records.length, 100);
  assert.equal(second.records[0].id, 'custom-100');
  assert.equal((await getAllCustomKnowledge()).length, 225);
});
});

describe("learnedKnowledgeRepository.test.ts", () => {
beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('migrates legacy learned entries once into IndexedDB', async () => {
  const legacyEntries = [
    { id: 'legacy-a', question: 'Câu hỏi cũ A', answer: 'Trả lời A' },
    { id: 'legacy-b', question: 'Câu hỏi cũ B', answer: 'Trả lời B' },
  ];

  assert.equal(await initializeLearnedKnowledgeRepository({ legacyEntries }), 2);
  assert.equal(await initializeLearnedKnowledgeRepository({
    legacyEntries: [{ id: 'must-not-import', question: 'Không nhập lại', answer: 'Không nhập' }],
  }), 2);

  const records = await getAllLearnedKnowledge();
  assert.deepEqual(records.map((record) => record.id), ['legacy-a', 'legacy-b']);
  assert.deepEqual(await getKnowledgeMetadata('legacy-learned-migration-v1'), {
    completed: true,
    imported: 2,
    completedAt: (await getKnowledgeMetadata('legacy-learned-migration-v1')).completedAt,
  });
});

test('does not mark a failed legacy migration complete and permits a safe retry', async () => {
  const duplicateLegacyEntries = [
    { id: 'duplicate', question: 'Câu hỏi A', answer: 'Trả lời A' },
    { id: 'duplicate', question: 'Câu hỏi B', answer: 'Trả lời B' },
  ];

  await assert.rejects(
    initializeLearnedKnowledgeRepository({ legacyEntries: duplicateLegacyEntries }),
    /ID bị trùng/,
  );
  assert.equal(await getKnowledgeMetadata('legacy-learned-migration-v1'), undefined);
  assert.equal(await getLearnedKnowledgeCount(), 0);

  assert.equal(await initializeLearnedKnowledgeRepository({
    legacyEntries: [{ id: 'retry-entry', question: 'Câu hỏi retry', answer: 'Trả lời retry' }],
  }), 1);
  assert.equal((await getAllLearnedKnowledge())[0].id, 'retry-entry');
  assert.equal(
    (await getKnowledgeMetadata('legacy-learned-migration-v1')).completed,
    true,
  );
});

test('merges missing legacy IDs without overwriting existing IndexedDB records', async () => {
  await putKnowledgeRecord({
    id: 'existing',
    question: 'Bản ghi đã có',
    answer: 'Dữ liệu IndexedDB mới hơn.',
  }, { source: 'learned' });

  await initializeLearnedKnowledgeRepository({
    legacyEntries: [
      { id: 'existing', question: 'Bản ghi cũ', answer: 'Không được ghi đè.' },
      { id: 'missing', question: 'Bản ghi còn thiếu', answer: 'Được nhập bổ sung.' },
    ],
  });

  const records = await getAllLearnedKnowledge();
  assert.equal(records.length, 2);
  assert.equal(records.find((record) => record.id === 'existing').answer, 'Dữ liệu IndexedDB mới hơn.');
  assert.equal(records.find((record) => record.id === 'missing').answer, 'Được nhập bổ sung.');
});

test('supports incremental CRUD without rewriting the full learned source', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  await saveLearnedKnowledgeRecord({
    id: 'new-entry',
    question: 'Kiến thức mới',
    answer: 'Nội dung mới',
  });
  await saveLearnedKnowledgeRecord({
    id: 'new-entry',
    question: 'Kiến thức đã cập nhật',
    answer: 'Nội dung cập nhật',
  });

  assert.equal(await getLearnedKnowledgeCount(), 1);
  assert.equal((await getAllLearnedKnowledge())[0].answer, 'Nội dung cập nhật');

  await removeLearnedKnowledgeRecord('new-entry');
  assert.equal(await getLearnedKnowledgeCount(), 0);
});

test('review rejection preserves the original and acceptance creates a retained version', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  const original = {
    id: 'review-entry',
    question: 'Câu hỏi đang lưu',
    answer: 'Câu trả lời gốc.',
  };
  await saveLearnedKnowledgeRecord(original);

  const rejectedProposal = await createLearnedKnowledgeReviewProposal({
    recordId: original.id,
    proposedRecord: { ...original, answer: 'Câu trả lời bị từ chối.' },
    similarity: 0.9,
  });
  assert.ok(rejectedProposal);
  assert.equal((await getAllLearnedKnowledge())[0].answer, original.answer);
  assert.equal((await getPendingLearnedKnowledgeReviews()).length, 1);
  assert.deepEqual(
    await resolveLearnedKnowledgeReview(rejectedProposal.proposalId, 'reject'),
    { status: 'rejected' }
  );
  assert.equal((await getAllLearnedKnowledge())[0].answer, original.answer);

  const acceptedProposal = await createLearnedKnowledgeReviewProposal({
    recordId: original.id,
    proposedRecord: { ...original, answer: 'Câu trả lời được duyệt.' },
    similarity: 0.95,
  });
  assert.ok(acceptedProposal);
  const resolution = await resolveLearnedKnowledgeReview(acceptedProposal.proposalId, 'accept');
  assert.ok(resolution);
  assert.equal(resolution.status, 'accepted');
  assert.equal((await getAllLearnedKnowledge())[0].answer, 'Câu trả lời được duyệt.');

  const versions = await getLearnedKnowledgeVersions(original.id);
  assert.equal(versions.length, 2);
  assert.ok(versions.some((version: { content: { answer: string } }) =>
    version.content.answer === original.answer));
  assert.ok(versions.some((version: { content: { answer: string } }) =>
    version.content.answer === 'Câu trả lời được duyệt.'));
  assert.equal((await getPendingLearnedKnowledgeReviews()).length, 0);
});

test('a stale review proposal cannot overwrite a record changed after proposal creation', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  await saveLearnedKnowledgeRecord({
    id: 'stale-review',
    question: 'Câu hỏi cũ',
    answer: 'Nội dung gốc.',
  });
  const proposal = await createLearnedKnowledgeReviewProposal({
    recordId: 'stale-review',
    proposedRecord: {
      id: 'stale-review',
      question: 'Câu hỏi cũ',
      answer: 'Nội dung đề xuất.',
    },
    similarity: 0.9,
  });
  assert.ok(proposal);

  await saveLearnedKnowledgeRecord({
    id: 'stale-review',
    question: 'Câu hỏi cũ',
    answer: 'Nội dung đã đổi trong lúc chờ duyệt.',
  });

  assert.deepEqual(
    await resolveLearnedKnowledgeReview(proposal.proposalId, 'accept'),
    { status: 'stale' }
  );
  assert.equal((await getAllLearnedKnowledge())[0].answer, 'Nội dung đã đổi trong lúc chờ duyệt.');
});

test('provides bounded learned-knowledge pages and full export iteration', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  await replaceAllLearnedKnowledge(Array.from({ length: 425 }, (_, index) => ({
    id: `entry-${String(index).padStart(3, '0')}`,
    question: `Câu hỏi ${index}`,
    answer: `Nội dung ${index}`,
  })));

  const first = await getLearnedKnowledgePage({ limit: 100 });
  const second = await getLearnedKnowledgePage({
    afterId: first.nextCursor,
    limit: 100,
  });
  const all = await getAllLearnedKnowledge();

  assert.equal(first.records.length, 100);
  assert.equal(second.records[0].id, 'entry-100');
  assert.equal(all.length, 425);
  assert.equal(new Set(all.map((record) => record.id)).size, 425);
});
});

describe("knowledgeSearchClient.test.ts", () => {
type WorkerMessage = { type: string, requestId: number, [key: string]: unknown };
type WorkerEvent = { data?: unknown, message?: string };
type WorkerListener = (event: WorkerEvent) => void;

let lastWorker: FakeWorker | undefined;
const originalWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');

class FakeWorker {
  listeners = new Map<string, WorkerListener[]>();
  messages: WorkerMessage[] = [];
  terminated = false;

  constructor() {
    lastWorker = this;
  }

  addEventListener(type: string, listener: WorkerListener) {
    const listeners = this.listeners.get(type) || [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  removeEventListener(type: string, listener: WorkerListener) {
    this.listeners.set(type, (this.listeners.get(type) || [])
      .filter((registered: WorkerListener) => registered !== listener));
  }

  postMessage(message: WorkerMessage, _transfer?: Transferable[]) {
    this.messages.push(message);
  }

  terminate() {
    this.terminated = true;
  }

  emit(type: string, data?: unknown) {
    const event = type === 'message'
      ? { data }
      : { message: 'worker failure' };
    for (const listener of this.listeners.get(type) || []) listener(event);
  }
}

function getLastWorker() {
  if (!lastWorker) throw new Error('Fake worker was not created.');
  return lastWorker;
}

beforeEach(() => {
  lastWorker = undefined;
  Object.defineProperty(globalThis, 'Worker', {
    configurable: true,
    writable: true,
    value: FakeWorker,
  });
});

afterEach(() => {
  if (originalWorker) {
    Object.defineProperty(globalThis, 'Worker', originalWorker);
  } else {
    Reflect.deleteProperty(globalThis, 'Worker');
  }
});

test('resolves detailed search results and reports progress without settling early', async () => {
  const client = createKnowledgeSearchClient();
  const progress: unknown[] = [];
  const resultPromise = client.searchDetailed('Câu hỏi', {
    timeoutMs: 1000,
    onProgress: (item: unknown) => progress.push(item),
  });
  const worker = getLastWorker();
  const { requestId } = worker.messages[0];

  worker.emit('message', { requestId, progress: { stage: 'searching' } });
  worker.emit('message', {
    requestId,
    result: { status: 'matched' },
    candidates: [{ id: 'one' }],
  });

  assert.deepEqual(progress, [{ stage: 'searching' }]);
  assert.deepEqual(await resultPromise, {
    result: { status: 'matched' },
    candidates: [{ id: 'one' }],
  });
  client.dispose();
});

test('rejects worker errors and terminates the worker after a request timeout', async () => {
  const failedClient = createKnowledgeSearchClient();
  const failedRequest = failedClient.search('Câu hỏi', { timeoutMs: 1000 });
  const failedWorker = getLastWorker();
  const failedRequestId = failedWorker.messages[0].requestId;
  failedWorker.emit('message', { requestId: failedRequestId, error: 'Invalid query' });
  await assert.rejects(failedRequest, /Invalid query/);
  failedClient.dispose();

  const timeoutClient = createKnowledgeSearchClient();
  const timeoutRequest = timeoutClient.search('Câu hỏi', { timeoutMs: 5 });
  const timeoutWorker = getLastWorker();
  await assert.rejects(timeoutRequest, /vượt quá thời gian chờ 5 ms/);
  assert.equal(timeoutWorker.terminated, true);
});

test('aborting one operation terminates the worker and rejects all pending requests', async () => {
  const client = createKnowledgeSearchClient();
  const controller = new AbortController();
  const cancelledRequest = client.search('Câu hỏi A', {
    timeoutMs: 1000,
    signal: controller.signal,
  });
  const concurrentRequest = client.search('Câu hỏi B', { timeoutMs: 1000 });
  const worker = getLastWorker();

  controller.abort();

  await assert.rejects(cancelledRequest, { name: 'AbortError' });
  await assert.rejects(concurrentRequest, /đã dừng do một yêu cầu bị hủy/);
  assert.equal(worker.terminated, true);
});
});

describe("chatStorage.test.ts", () => {
function createMemoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem(key: string) {
      return store.has(key) ? store.get(key)! : null;
    },
    setItem(key: string, value: string) {
      store.set(key, String(value));
    },
    removeItem(key: string) {
      store.delete(key);
    },
  };
}

test('saveChatHistory and loadChatHistory persist messages and reset isStreaming', () => {
  const storage = createMemoryStorage();
  const messages = [
    { id: 'u1', sender: 'user', text: 'What is recursion?', time: '10:00' },
    {
      id: 'b1',
      sender: 'bot',
      text: 'Ngưỡng cồn bằng 0.',
      time: '10:00',
      isStreaming: true,
    },
  ];

  assert.equal(saveChatHistory(messages, storage), true);

  const loaded = loadChatHistory(storage);
  assert.equal(loaded.length, 2);
  assert.equal(loaded[0].text, 'What is recursion?');
  assert.equal(loaded[1].isStreaming, false);
});

test('loadChatHistory handles corrupted or non-array data safely', () => {
  const storage = createMemoryStorage();
  storage.setItem(CHAT_STORAGE_KEY, '{broken-json');
  assert.deepEqual(loadChatHistory(storage), []);

  storage.setItem(CHAT_STORAGE_KEY, JSON.stringify({ invalid: true }));
  assert.deepEqual(loadChatHistory(storage), []);
});

test('clearChatHistory removes saved conversation from storage', () => {
  const storage = createMemoryStorage();
  saveChatHistory(
    [{ id: 'u1', sender: 'user', text: 'Xin chào', time: '09:30' }],
    storage
  );
  assert.equal(loadChatHistory(storage).length, 1);

  assert.equal(clearChatHistory(storage), true);
  assert.deepEqual(loadChatHistory(storage), []);
});

test('custom knowledge can be saved, loaded, imported, and merged by id', () => {
  const storage = createMemoryStorage();
  const original = {
    id: 'custom-1',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ và giữ khoảng cách.',
  };
  const updated = { ...original, answer: 'Giảm tốc độ, tránh phanh gấp.' };

  assert.equal(saveCustomKnowledge([original], storage), true);
  assert.deepEqual(loadCustomKnowledge(storage), [original]);

  const imported = parseKnowledgeImport(
    JSON.stringify({ ...demiKnowledgeData, qaData: [updated] })
  );
  assert.deepEqual(mergeKnowledgeEntries(loadCustomKnowledge(storage), imported), [
    updated,
  ]);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), JSON.stringify([original]));
});


test('malformed saved chat history is not overwritten during initialization', () => {
  const storage = createMemoryStorage();
  storage.setItem(CHAT_STORAGE_KEY, 'not json');

  assert.deepEqual(loadChatHistory(storage), []);
  assert.equal(saveChatHistory([], storage), false);
  assert.equal(storage.getItem(CHAT_STORAGE_KEY), 'not json');
});

test('base signature changes preserve existing user overrides and learned entries', () => {
  const storage = createMemoryStorage();
  const oldOverride = {
    id: 'existing-answer',
    keywords: ['đường trơn'],
    answer: 'Câu trả lời cũ.',
  };
  const learnedEntry = {
    id: 'custom-learned',
    keywords: ['đường trơn'],
    answer: 'Dữ liệu đã học.',
  };
  const savedEntries = [oldOverride, learnedEntry];

  assert.equal(saveCustomKnowledge(savedEntries, storage), true);
  assert.deepEqual(loadCustomKnowledge(storage, 'base-v1'), savedEntries);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'base-v1');

  assert.deepEqual(loadCustomKnowledge(storage, 'base-v2'), savedEntries);
  assert.deepEqual(loadCustomKnowledge(storage, 'base-v3'), savedEntries);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), JSON.stringify(savedEntries));
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'base-v3');
});

test('malformed custom knowledge storage is not overwritten by a later save', () => {
  const storage = createMemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_KEY, 'not json');

  assert.deepEqual(loadCustomKnowledge(storage), []);
  assert.equal(saveCustomKnowledge([], storage), false);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), 'not json');
});

test('knowledge export keeps the source structure and import restores learned data', () => {
  const originalEntry = demiKnowledgeData.qaData[0];
  const updatedBaseEntry = {
    ...originalEntry,
    answer: `${originalEntry.answer} Nội dung đã cập nhật.`,
  };
  const learnedEntry = {
    id: 'custom-round-trip',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ và giữ khoảng cách.',
  };
  const exportData = createKnowledgeExport(demiKnowledgeData, [
    updatedBaseEntry,
    learnedEntry,
  ]);

  assert.deepEqual(Object.keys(exportData), Object.keys(demiKnowledgeData));
  assert.deepEqual(
    exportData.suggestedQuestions,
    demiKnowledgeData.suggestedQuestions
  );
  assert.deepEqual(exportData.legalSources, demiKnowledgeData.legalSources);
  assert.deepEqual(
    Object.keys(exportData.qaData[0]),
    Object.keys(demiKnowledgeData.qaData[0])
  );
  assert.equal(
    exportData.qaData.length,
    demiKnowledgeData.qaData.length + 1
  );

  const importedFile = parseKnowledgeFile(JSON.stringify(exportData));
  assert.deepEqual(importedFile, exportData);
  const importedEntries = importedFile.qaData;
  const restoredOverrides = getKnowledgeOverrides(
    demiKnowledgeData.qaData,
    importedEntries
  );
  assert.deepEqual(restoredOverrides, [updatedBaseEntry, learnedEntry]);
  const storage = createMemoryStorage();
  const staleEntry = {
    id: 'stale-local',
    keywords: ['dữ liệu cũ'],
    answer: 'Không còn trong file nhập.',
  };
  assert.equal(saveCustomKnowledge([staleEntry], storage), true);
  assert.equal(saveCustomKnowledge(restoredOverrides, storage), true);
  assert.deepEqual(loadCustomKnowledge(storage), restoredOverrides);

  const resetOverrides = getKnowledgeOverrides(
    demiKnowledgeData.qaData,
    demiKnowledgeData.qaData
  );
  assert.deepEqual(resetOverrides, []);
  assert.equal(saveCustomKnowledge(resetOverrides, storage), true);
  assert.deepEqual(loadCustomKnowledge(storage), []);
});

test('knowledge import rejects malformed or unsafe entries', () => {
  assert.throws(() => parseKnowledgeImport('{invalid json'), /JSON hợp lệ/);
  assert.throws(
    () => parseKnowledgeImport(JSON.stringify({ qaData: [] })),
    /cùng cấu trúc/
  );
  assert.throws(
    () => parseKnowledgeImport(JSON.stringify({
      suggestedQuestions: [],
      legalSources: [],
      qaData: [{ id: 'empty' }],
    })),
    /từ khóa hợp lệ/
  );
  assert.throws(
    () =>
      parseKnowledgeImport(
        JSON.stringify({
          ...demiKnowledgeData,
          suggestedQuestions: [
            demiKnowledgeData.suggestedQuestions[0],
            demiKnowledgeData.suggestedQuestions[0],
          ],
        })
      ),
    /mã bị trùng/
  );
});

test('learned and unknown questions persist without duplicate unknown records', () => {
  const storage = createMemoryStorage();
  const learned = [{id:'l1',question:'What is a function?',answer:'Trả lời',keywords:['function','programming'],status:'approved'}];
  assert.equal(saveLearnedKnowledge(learned, storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(recordUnknownQuestion('Câu hỏi chưa biết?', storage), true);
  assert.equal(recordUnknownQuestion('Câu hỏi chưa biết?', storage), true);
  assert.equal(loadUnknownQuestions(storage).length, 1);
  assert.equal(clearLearnedKnowledge(storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), []);
});
test('smart export preserves root schema and reports conflicting answers', () => {
  const learned = [{id:'learn1',question:'What is the English alphabet?',keywords:['english alphabet'],answer:'Câu trả lời khác'}];
  const report = createKnowledgeExportReport(demiKnowledgeData, learned);
  assert.deepEqual(Object.keys(report.data), Object.keys(demiKnowledgeData));
  assert.deepEqual(report.data.legalSources, demiKnowledgeData.legalSources);
  assert.equal(report.stats.original, demiKnowledgeData.qaData.length);
  assert.ok(report.stats.conflicts >= 0);
});

test('semantic duplicate detection matches paraphrases and separates unrelated topics', () => {
 const a={question:'How do I explain an algorithm?'};
 const b={question:'Explain an algorithm in simple steps?'};
 const unrelated={question:'How can I improve my writing?'};
 assert.equal(semanticDuplicate(a,b),true);
 assert.equal(semanticDuplicate(a,unrelated),false);
});
test('export conflict resolution lets the user keep either answer', () => {
 const learned=[{id:'learn-x',question:'What is the English alphabet?',keywords:['english alphabet'],answer:'A different definition.'}];
 assert.equal(semanticDuplicate({question:'What is the English alphabet?'},{question:'English alphabet'}),true);
 const report=createKnowledgeExportReport(demiKnowledgeData,learned);
 assert.ok(report.conflicts.length>0);
 const existing=resolveKnowledgeExportConflicts(demiKnowledgeData,learned,['keep_existing']);
 assert.equal(existing.conflicts.length,0);
 const replacement=resolveKnowledgeExportConflicts(demiKnowledgeData,learned,report.conflicts.map(()=>'keep_learned'));
 assert.equal(replacement.conflicts.length,0);
});
test('learning snapshots can restore learned, unknown and history data', () => {
 const storage=createMemoryStorage();
 saveLearnedKnowledge([{id:'one',question:'Câu hỏi?',answer:'Câu trả lời',keywords:[]}],storage);
 recordUnknownQuestion('Câu chưa biết?',storage);
 recordLearningHistory({action:'learn',question:'Câu hỏi?'},storage);
 const snapshot=createLearningSnapshot(storage);
 saveLearnedKnowledge([],storage);
 assert.equal(restoreLearningSnapshot(snapshot,storage),true);
 assert.equal(loadLearnedKnowledge(storage).length,1);
 assert.equal(loadUnknownQuestions(storage).length,1);
 assert.equal(loadLearningHistory(storage).length,1);
});
test('malformed localStorage values are handled safely', () => {
 const storage=createMemoryStorage();
 storage.setItem('custom_learned','not json');
 storage.setItem('custom_unknown_questions','{}');
 assert.deepEqual(loadLearnedKnowledge(storage),[]);
 assert.deepEqual(loadUnknownQuestions(storage),[]);
 assert.equal(saveLearnedKnowledge([{id:'ok',question:'Q?',answer:'A'}],storage),false);
 assert.equal(storage.getItem('custom_learned'),'not json');
 assert.equal(storage.getItem('custom_unknown_questions'),'{}');
});



test('ID-based legacy merge preserves fields not present in an incoming update', () => {
  const original = {
    ...demiKnowledgeData.qaData[0],
    legalNote: 'Phần mở rộng cần giữ nguyên',
  };
  const merged = mergeKnowledgeEntries(
    [original],
    [{
      id: original.id,
      keywords: ['từ khóa đã cập nhật'],
      answer: 'Câu trả lời cập nhật',
    }],
  );

  assert.equal(merged.length, 1);
  assert.equal(merged[0].answer, 'Câu trả lời cập nhật');
  assert.equal(merged[0].legalNote, original.legalNote);
});


test('choosing a learned answer preserves the original knowledge entry', () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [{
      id: 'algorithm-explainer',
      keywords: ['explain an algorithm'],
      answer: 'The original explanation.',
      sourceNote: 'Keep this original field.',
    }],
  };
  const learned = [{
    id: 'learned-algorithm-explainer',
    question: 'Explain an algorithm',
    keywords: ['algorithm'],
    answer: 'A new explanation.',
  }];
  const report = createKnowledgeExportReport(base, learned);
  assert.equal(report.conflicts.length, 1);

  const keepExisting = resolveKnowledgeExportConflicts(base, learned, ['keep_existing']);
  assert.equal(keepExisting.conflicts.length, 0);
  assert.equal(keepExisting.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(keepExisting.stats.skipped, 1);

  const skip = resolveKnowledgeExportConflicts(base, learned, ['skip']);
  assert.equal(skip.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(skip.stats.skipped, 1);

  const resolved = resolveKnowledgeExportConflicts(base, learned, ['keep_learned']);
  assert.equal(resolved.conflicts.length, 0);
  assert.equal(resolved.data.qaData.length, 2);
  assert.equal(resolved.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(resolved.data.qaData[0].sourceNote, base.qaData[0].sourceNote);
  assert.ok(resolved.data.qaData.some((entry: { answer: string }) => entry.answer === learned[0].answer));
});


test('rejects learned entries that are not approved', () => {
  const storage = createMemoryStorage();
  assert.equal(
    saveLearnedKnowledge([{
      id: 'pending',
      question: 'Câu hỏi chưa duyệt?',
      answer: 'Câu trả lời chưa duyệt.',
      status: 'pending',
    }], storage),
    false,
  );
  assert.deepEqual(loadLearnedKnowledge(storage), []);
});


test('rejects malformed legal source URLs and effective dates on JSON import', () => {
  const source = {
    id: 'test-source',
    title: 'Test source',
    url: 'https://example.com/source',
    effectiveDate: '2025-01-01',
  };
  const badUrl = {
    ...demiKnowledgeData,
    legalSources: [{
      ...source,
      id: 'bad-url',
      url: 'file:///local-law.pdf',
    }],
  };
  assert.throws(() => parseKnowledgeFile(JSON.stringify(badUrl)), /URL HTTP\(S\)/);

  const badDate = {
    ...demiKnowledgeData,
    legalSources: [{
      ...source,
      id: 'bad-date',
      effectiveDate: '15-08-2026',
    }],
  };
  assert.throws(() => parseKnowledgeFile(JSON.stringify(badDate)), /ngày hiệu lực/);
});


test('learning settings persist the lifetime learning counter and protect malformed data', () => {
  const storage = createMemoryStorage();
  assert.equal(saveLearningSettings({ learningCount: 7 }, storage), true);
  assert.deepEqual(loadLearningSettings(storage), { learningCount: 7 });

  storage.setItem(LEARNING_SETTINGS_KEY, 'not json');
  assert.deepEqual(loadLearningSettings(storage), {});
  assert.equal(saveLearningSettings({ learningCount: 8 }, storage), false);
  assert.equal(storage.getItem(LEARNING_SETTINGS_KEY), 'not json');
});

test('source JSON root, QA extensions and original record fields survive parsing and export', () => {
  const source = {
    ...demiKnowledgeData,
    extraRootMetadata: { version: 2, preserved: true },
    qaData: demiKnowledgeData.qaData.map((item, index) =>
      index === 0 ? { ...item, legalNote: 'Giữ trường mở rộng', keywords: ['  từ khóa nguyên gốc  '] , answer: '  câu trả lời nguyên gốc  ' } : item
    ),
  };
  const parsed = parseKnowledgeFile(JSON.stringify(source));
  assert.deepEqual(parsed, source);

  const learned = [{
    id: 'learn-extra',
    question: 'Câu hỏi hoàn toàn mới về đường trơn?',
    answer: 'Giảm tốc độ và giữ khoảng cách.',
    keywords: ['đường trơn'],
    status: 'approved',
  }];
  const report = createKnowledgeExportReport(parsed, learned);
  assert.deepEqual(report.data.extraRootMetadata, source.extraRootMetadata);
  assert.deepEqual(report.data.qaData[0], source.qaData[0]);
  assert.deepEqual(Object.keys(report.data.qaData[0]), Object.keys(source.qaData[0]));
  assert.deepEqual(
    Object.keys(report.data.qaData.at(-1)).sort(),
    ['id', 'keywords', 'answer'].sort(),
  );
});

test('chat history preserves original unknown-question metadata after reload', () => {
  const storage = createMemoryStorage();
  const message = {
    id: 'unknown-1',
    sender: 'bot',
    text: 'Chưa có thông tin.',
    time: '08:30',
    unknownQuestion: 'Câu hỏi nguyên bản chưa biết?',
    knowledgeOrigin: 'user_learning',
    isStreaming: false,
  };
  assert.equal(saveChatHistory([message], storage), true);
  assert.equal(loadChatHistory(storage)[0].unknownQuestion, message.unknownQuestion);
  assert.equal(loadChatHistory(storage)[0].knowledgeOrigin, 'user_learning');
});

test('export keeps the original entry and its fields when accepting a learned conflict', () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [{
      id: 'extended-algorithm',
      keywords: ['explain an algorithm'],
      answer: 'Câu trả lời gốc.',
      legalNote: 'Không được xóa trường này.',
    }],
  };
  const learned = [{
    id: 'learned-algorithm',
    question: 'Explain an algorithm',
    keywords: ['algorithm'],
    answer: 'Câu trả lời đã học.',
  }];
  const report = createKnowledgeExportReport(base, learned);
  assert.equal(report.conflicts.length, 1);

  const unresolved = resolveKnowledgeExportConflicts(base, learned, []);
  assert.equal(unresolved.conflicts.length, 1);

  const resolved = resolveKnowledgeExportConflicts(base, learned, ['keep_learned']);
  assert.equal(resolved.conflicts.length, 0);
  assert.equal(resolved.data.qaData.length, 2);
  assert.equal(resolved.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(resolved.data.qaData[0].legalNote, 'Không được xóa trường này.');
  assert.ok(resolved.data.qaData.some((entry: { answer: string }) =>
    entry.answer === learned[0].answer
  ));
});

test('snapshot restore rolls back earlier writes when a later localStorage write fails', () => {
  const backing = createMemoryStorage();
  backing.setItem('custom_learned', JSON.stringify([{ id: 'old', question: 'Q?', answer: 'A' }]));
  backing.setItem('custom_unknown_questions', JSON.stringify([{ question: 'Old unknown' }]));
  backing.setItem('custom_learning_history', JSON.stringify([{ action: 'old' }]));

  let failOnce = true;
  const storage = {
    getItem: (key: string) => backing.getItem(key),
    removeItem: (key: string) => backing.removeItem(key),
    setItem: (key: string, value: string) => {
      if (key === 'custom_unknown_questions' && failOnce) {
        failOnce = false;
        throw new Error('simulated quota error');
      }
      backing.setItem(key, value);
    },
  };
  const snapshot = {
    learned: [{ id: 'new', question: 'New?', answer: 'New answer' }],
    unknown: [{ question: 'New unknown' }],
    history: [{ action: 'new' }],
  };

  assert.equal(restoreLearningSnapshot(snapshot, storage), false);
  assert.equal(loadLearnedKnowledge(backing)[0].id, 'old');
  assert.equal(loadLearnedKnowledge(backing)[0].answer, 'A');
  assert.deepEqual(loadUnknownQuestions(backing), [{ question: 'Old unknown' }]);
  assert.deepEqual(loadLearningHistory(backing), [{ action: 'old' }]);
});


test('delete one learning history entry without changing learned or unknown data', () => {
  const storage = createMemoryStorage();
  const learned = [{ id: 'keep', question: 'Câu hỏi?', answer: 'Trả lời', keywords: [] }];
  saveLearnedKnowledge(learned, storage);
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Mục một' }, storage);
  recordLearningHistory({ action: 'edit', question: 'Mục hai' }, storage);

  assert.equal(deleteLearningHistoryEntry(0, storage), true);
  assert.equal(loadLearningHistory(storage).length, 1);
  assert.equal(loadLearningHistory(storage)[0].question, 'Mục một');
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(loadUnknownQuestions(storage).length, 1);
  assert.equal(deleteLearningHistoryEntry(9, storage), false);
});

test('clear all learning history while preserving learned and unknown data', () => {
  const storage = createMemoryStorage();
  const learned = [{ id: 'keep', question: 'Câu hỏi?', answer: 'Trả lời', keywords: [] }];
  saveLearnedKnowledge(learned, storage);
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Mục một' }, storage);

  assert.equal(clearLearningHistory(storage), true);
  assert.deepEqual(loadLearningHistory(storage), []);
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(loadUnknownQuestions(storage).length, 1);
});

test('clearing learned data preserves prior history so the clear action can be undone', () => {
  const storage = createMemoryStorage();
  saveLearnedKnowledge([{ id: 'l1', question: 'Question?', answer: 'Answer' }], storage);
  recordLearningHistory({ action: 'learn', question: 'Question?' }, storage);
  const before = createLearningSnapshot(storage);
  assert.equal(clearLearnedKnowledge(storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), []);
  assert.equal(loadLearningHistory(storage).length, 1);
  assert.equal(restoreLearningSnapshot({ learned: [], unknown: [], history: [null] }, storage), false);
  assert.equal(restoreLearningSnapshot(before, storage), true);
  assert.equal(loadLearnedKnowledge(storage).length, 1);
});


test('full backup exports all offline data in one versioned JSON and restores it', () => {
  const storage = createMemoryStorage();
  const learned = [{
    id: 'learned-backup',
    question: 'Câu hỏi được dạy?',
    answer: 'Câu trả lời do người dùng cung cấp.',
    keywords: ['câu hỏi', 'được dạy'],
    status: 'approved',
    source: 'user_learning',
  }];
  const custom = [{
    id: 'custom-backup',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ.',
  }];
  saveChatHistory([{ id: 'chat-1', sender: 'user', text: 'Xin chào', time: '09:00' }], storage);
  saveLearnedKnowledge(learned, storage);
  saveCustomKnowledge(custom, storage);
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Câu hỏi được dạy?' }, storage);
  saveLearningSettings({ learningCount: 12 }, storage);

  const backup = createFullBackup(demiKnowledgeData, storage);
  assert.equal(backup.format, 'demi-backup');
  assert.equal(backup.schemaVersion, 2);
  assert.deepEqual(backup.knowledgeHistory, { versions: [], reviews: [] });
  assert.deepEqual(backup.bundledKnowledge, demiKnowledgeData);
  const backupStorage = backup.storage as Record<string, any>;
  assert.equal(backupStorage[CHAT_STORAGE_KEY].length, 1);
  assert.equal(backupStorage.custom_learned[0].source, 'user_learning');
  assert.equal(backupStorage[LEARNING_SETTINGS_KEY].learningCount, 12);

  const parsed = parseFullBackup(JSON.stringify(backup));
  saveLearnedKnowledge([], storage);
  clearChatHistory(storage);
  assert.equal(restoreFullBackup(parsed, storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(loadChatHistory(storage)[0].text, 'Xin chào');
  assert.equal(loadCustomKnowledge(storage)[0].id, 'custom-backup');
  assert.equal(loadUnknownQuestions(storage)[0].question, 'Câu chưa biết?');
  assert.equal(loadLearningHistory(storage)[0].question, 'Câu hỏi được dạy?');
  assert.equal(loadLearningSettings(storage).learningCount, 12);
});

test('full backup reads legacy schema and defaults missing knowledge history safely', () => {
  const backup = createFullBackup(demiKnowledgeData, createMemoryStorage());
  const legacy = parseFullBackup(JSON.stringify({ ...backup, schemaVersion: 1, knowledgeHistory: undefined }));
  assert.equal(legacy.schemaVersion, 2);
  assert.deepEqual(legacy.knowledgeHistory, { versions: [], reviews: [] });
});

test('full backup validates and round-trips version and review history', () => {
  const history = {
    versions: [{
      source: 'learned',
      recordId: 'entry-1',
      versionId: 'version-1',
      content: { id: 'entry-1', question: 'Cũ?', answer: 'Cũ.' },
      createdAt: new Date().toISOString(),
      recordedAt: new Date().toISOString(),
      status: 'superseded',
    }],
    reviews: [{
      proposalId: 'review-1',
      source: 'learned',
      recordId: 'entry-1',
      originalRecord: { id: 'entry-1', question: 'Cũ?', answer: 'Cũ.' },
      proposedRecord: { id: 'entry-1', question: 'Cũ?', answer: 'Mới.' },
      basedOnVersionId: 'version-1',
      status: 'pending_review',
      createdAt: new Date().toISOString(),
    }],
  };
  const backup = createFullBackup(demiKnowledgeData, createMemoryStorage(), {}, history);
  assert.deepEqual(parseFullBackup(JSON.stringify(backup)).knowledgeHistory, history);
  assert.throws(() => parseFullBackup(JSON.stringify({
    ...backup,
    knowledgeHistory: { versions: [{ ...history.versions[0], status: 'deleted' }], reviews: [] },
  })), /lịch sử kiến thức/);
});

test('full backup uses authoritative IndexedDB overrides instead of stale or malformed localStorage mirrors', () => {
  const storage = createMemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_KEY, '{broken-custom-mirror');
  storage.setItem('custom_learned', '{broken-learned-mirror');

  const custom = [{
    id: 'indexed-custom',
    question: 'Kiến thức tùy chỉnh',
    keywords: ['kiến thức tùy chỉnh'],
    answer: 'Dữ liệu lấy từ IndexedDB.',
  }];
  const learned = [{
    id: 'indexed-learned',
    question: 'Kiến thức đã học',
    keywords: ['kiến thức đã học'],
    answer: 'Bản ghi mới nhất.',
  }];

  const backup = createFullBackup(demiKnowledgeData, storage, {
    [CUSTOM_KNOWLEDGE_KEY]: custom,
    custom_learned: learned,
  });

  const backupStorage = backup.storage as Record<string, unknown>;
  assert.deepEqual(backupStorage[CUSTOM_KNOWLEDGE_KEY], custom);
  assert.deepEqual(backupStorage.custom_learned, learned);
  const parsedStorage = parseFullBackup(JSON.stringify(backup)).storage as Record<string, unknown>;
  assert.deepEqual(parsedStorage.custom_learned, learned);
});

test('full backup rejects unknown schema versions and malformed storage without writing', () => {
  const storage = createMemoryStorage();
  const backup = createFullBackup(demiKnowledgeData, storage);
  assert.throws(
    () => parseFullBackup(JSON.stringify({ ...backup, schemaVersion: 999 })),
    /phiên bản backup/
  );
  const malformed = {
    ...backup,
    storage: { ...backup.storage, custom_learned: [{ id: 'broken' }] },
  };
  assert.throws(() => parseFullBackup(JSON.stringify(malformed)), /không hợp lệ/);
  storage.setItem('custom_learned', JSON.stringify([{ id: 'keep', question: 'Giữ?', answer: 'Giữ.' }]));
  assert.equal(restoreFullBackup(malformed, storage), false);
  assert.equal(loadLearnedKnowledge(storage)[0].id, 'keep');
});

test('full backup restore rolls back all earlier storage writes on quota failure', () => {
  const backing = createMemoryStorage();
  backing.setItem('custom_learned', JSON.stringify([{ id: 'old', question: 'Cũ?', answer: 'Cũ.' }]));
  backing.setItem(CHAT_STORAGE_KEY, JSON.stringify([{ id: 'old-chat', sender: 'user', text: 'Cũ', time: '08:00' }]));
  backing.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify([{
    id: 'old-custom',
    keywords: ['dữ liệu cũ'],
    answer: 'Câu trả lời cũ.',
  }]));
  const backupStorage = createMemoryStorage();
  saveChatHistory([{ id: 'new-chat', sender: 'user', text: 'Mới', time: '09:00' }], backupStorage);
  saveCustomKnowledge([{
    id: 'new-custom',
    keywords: ['dữ liệu mới'],
    answer: 'Câu trả lời mới.',
  }], backupStorage);
  const backup = createFullBackup(demiKnowledgeData, backupStorage);
  let failOnce = true;
  const storage = {
    getItem: (key: string) => backing.getItem(key),
    removeItem: (key: string) => backing.removeItem(key),
    setItem: (key: string, value: string) => {
      if (key === CUSTOM_KNOWLEDGE_KEY && failOnce) {
        failOnce = false;
        throw new Error('simulated quota error');
      }
      backing.setItem(key, value);
    },
  };
  assert.equal(restoreFullBackup(backup, storage), false);
  assert.equal(loadLearnedKnowledge(backing)[0].id, 'old');
  assert.equal(loadChatHistory(backing)[0].id, 'old-chat');
  assert.equal(loadCustomKnowledge(backing)[0].id, 'old-custom');
});


test('legacy storage and backup validation no longer truncate learned/custom data at 1000/500 entries', () => {
  const storage = createMemoryStorage();
  const learned = Array.from({ length: 1001 }, (_, index) => ({
    id: `learned-${index}`,
    question: `Câu hỏi learned ${index}?`,
    answer: `Câu trả lời ${index}.`,
    keywords: [`learned-${index}`],
    status: 'approved',
  }));
  const custom = Array.from({ length: 501 }, (_, index) => ({
    id: `custom-${index}`,
    keywords: [`custom-${index}`],
    answer: `Nội dung tùy chỉnh ${index}.`,
  }));

  assert.equal(saveLearnedKnowledge(learned, storage), true);
  assert.equal(loadLearnedKnowledge(storage).length, 1001);
  assert.equal(saveCustomKnowledge(custom, storage), true);
  assert.equal(loadCustomKnowledge(storage).length, 501);

  const backup = createFullBackup(demiKnowledgeData, storage);
  const parsed = parseFullBackup(JSON.stringify(backup));
  const parsedStorage = parsed.storage as Record<string, any>;
  assert.equal(parsedStorage.custom_learned.length, 1001);
  assert.equal(parsedStorage[CUSTOM_KNOWLEDGE_KEY].length, 501);
});
});


// Generation indexing invariants are kept in the main Node test suite.

test('generation normalization preserves v13 pack identity and trimmed aliases', () => {
  const normalized = normalizeGenerationRecord({
    id: 'pack:record',
    packId: 'pack',
    question: '  Câu hỏi kiểm thử?  ',
    answer: '  Nội dung kiểm thử.  ',
    aliases: [' alias ', 'alias', ''],
    keywords: [' keyword ', 'keyword'],
    updatedAt: '2026-12-04T00:00:00.000Z',
    status: 'published',
    trustLevel: 'curated',
  }, 'pack');
  assert.equal(normalized.id, 'pack:record');
  assert.equal(normalized.packId, 'pack');
  assert.equal(normalized.question, 'Câu hỏi kiểm thử?');
  assert.equal(normalized.answer, 'Nội dung kiểm thử.');
  assert.deepEqual(normalized.aliases, ['alias', 'keyword']);
  assert.deepEqual(normalized.keywords, ['keyword']);
  assert.equal(normalized.status, 'approved');
  assert.equal(normalized.trustLevel, 'curated');
});

test('builds unique deterministic postings for every generation index', () => {
  const rows = buildGenerationIndexRows({
    id: 'item:1',
    source: 'learned',
    tokens: ['hello', 'hello', 'world'],
    normalizedAliases: ['xin chao', 'xin chao'],
    vectorKeys: ['v:1', 'v:2'],
    pretrainedVectorKeys: ['p/1'],
  }, { generationId: 'generation-A' });

  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens].map((row: { key: string[] }) => row.key), [
    ['generation-A', 'hello', 'learned', 'item:1'],
    ['generation-A', 'world', 'learned', 'item:1'],
  ]);
  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens][0].recordKey,
    ['generation-A', 'learned', 'item:1']);
  assert.equal(rows[GENERATION_INDEX_STORES.aliases].length, 1);
  assert.equal(rows[GENERATION_INDEX_STORES.vectorKeys].length, 2);
  assert.equal(rows[GENERATION_INDEX_STORES.pretrainedVectorKeys].length, 1);
});

test('keeps arbitrary Unicode and delimiters as distinct compound key parts', () => {
  const rows = buildGenerationIndexRows({
    id: 'id|with|pipes',
    source: 'custom',
    tokens: ['dấu|gạch', 'emoji-😀', '日本語'],
  }, { generationId: 'gen|一' });

  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens].map((row: { key: string[] }) => row.key), [
    ['gen|一', 'dấu|gạch', 'custom', 'id|with|pipes'],
    ['gen|一', 'emoji-😀', 'custom', 'id|with|pipes'],
    ['gen|一', '日本語', 'custom', 'id|with|pipes'],
  ]);
});

test('isolates identical postings across generations', () => {
  const record = { id: 'same', source: 'learned', tokens: ['shared'] };
  const first = buildGenerationIndexRows(record, { generationId: 'g1' });
  const second = buildGenerationIndexRows(record, { generationId: 'g2' });

  assert.notDeepEqual(
    first[GENERATION_INDEX_STORES.tokens][0].key,
    second[GENERATION_INDEX_STORES.tokens][0].key
  );
  assert.equal(first[GENERATION_INDEX_STORES.tokens][0].value,
    second[GENERATION_INDEX_STORES.tokens][0].value);
});

test('ignores malformed optional index arrays but rejects invalid identity', () => {
  const rows = buildGenerationIndexRows({
    id: 'record',
    source: 'learned',
    tokens: 'not-an-array',
  }, { generationId: 'g1' });

  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens], []);
  assert.throws(() => buildGenerationIndexRows({}, { generationId: 'g1' }), /record.source/);
  assert.throws(() => buildGenerationIndexRows({
    id: 'record', source: 'learned',
  }), /generationId/);
});

test('returns the exact compound key for record-scoped cleanup', () => {
  assert.deepEqual(getGenerationRecordIndexKey({
    generationId: 'g1',
    source: 'pack',
    recordId: 'pack:record',
  }), ['g1', 'pack', 'pack:record']);
});


test('creates generation-scoped stores and record cleanup indexes in IndexedDB', async () => {
  const databaseName = `demi-generation-schema-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => {
    createGenerationStores({
      database: request.result,
      transaction: request.transaction,
    });
  };
  const database = await requestResult(request);

  try {
    assert.deepEqual(
      [...database.objectStoreNames].sort(),
      Object.values(GENERATION_STORE_NAMES).sort()
    );

    const transaction = database.transaction(
      [GENERATION_STORE_NAMES.records, GENERATION_STORE_NAMES.tokens],
      'readwrite'
    );
    const records = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const tokens = transaction.objectStore(GENERATION_STORE_NAMES.tokens);
    records.put({
      generationId: 'g-active',
      source: 'learned',
      id: 'record-1',
      normalizedQuestion: 'hello',
      categoryId: 'general',
      status: 'approved',
    });
    tokens.put({
      generationId: 'g-active',
      value: 'hello',
      source: 'learned',
      recordId: 'record-1',
      key: ['g-active', 'hello', 'learned', 'record-1'],
      recordKey: ['g-active', 'learned', 'record-1'],
    });
    await transactionResult(transaction);

    const verify = database.transaction(GENERATION_STORE_NAMES.tokens, 'readonly');
    const postings = await requestResult(
      verify.objectStore(GENERATION_STORE_NAMES.tokens)
        .index('record')
        .getAll(IDBKeyRange.only(['g-active', 'learned', 'record-1']))
    );
    await transactionResult(verify);
    assert.equal(postings.length, 1);
    assert.deepEqual(postings[0].key, ['g-active', 'hello', 'learned', 'record-1']);
  } finally {
    database.close();
    await new Promise((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = resolve;
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation schema test database deletion was blocked.'));
    });
  }
});

test('rejects an incompatible pre-existing generation store instead of silently using it', async () => {
  const databaseName = `demi-generation-schema-invalid-${Date.now()}-${Math.random()}`;
  const create = indexedDB.open(databaseName, 1);
  create.onupgradeneeded = () => {
    create.result.createObjectStore(GENERATION_STORE_NAMES.records, { keyPath: 'id' });
  };
  const database = await requestResult(create);
  database.close();

  const upgrade = indexedDB.open(databaseName, 2);
  upgrade.onupgradeneeded = () => {
    const versionChange = upgrade.transaction;
    assert.ok(versionChange);
    assert.throws(() => createGenerationStores({
      database: upgrade.result,
      transaction: versionChange,
    }), /incompatible keyPath/);
    versionChange.abort();
  };
  await new Promise<void>((resolve) => {
    upgrade.onerror = () => resolve();
    upgrade.onsuccess = () => {
      upgrade.result.close();
      resolve();
    };
  });

  await new Promise((resolve, reject) => {
    const deletion = indexedDB.deleteDatabase(databaseName);
    deletion.onsuccess = resolve;
    deletion.onerror = () => reject(deletion.error);
    deletion.onblocked = () => reject(new Error('Invalid schema test database deletion was blocked.'));
  });
});


test('generation lifecycle activates, rolls back, and deletes only inactive generations', async () => {
  const databaseName = `demi-generation-lifecycle-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => {
    request.result.createObjectStore('metadata', { keyPath: 'key' });
    createGenerationStores({
      database: request.result,
      transaction: request.transaction,
    });
  };
  const database = await requestResult(request);
  const lifecycle = new GenerationLifecycleManager(database, { batchSize: 2 });

  try {
    await lifecycle.createGeneration({ generationId: 'g1' });
    const first = new GenerationKnowledgeRepository(database, 'g1');
    await first.setKnowledgeMetadata('generation-test-metadata', { ready: true, count: 1 });
    assert.deepEqual(
      await first.getKnowledgeMetadata('generation-test-metadata'),
      { ready: true, count: 1 },
    );
    await assert.rejects(
      first.setKnowledgeMetadata(GENERATION_ACTIVE_POINTER_KEY, { generationId: 'attacker' }),
      /reserved/,
    );
    assert.equal(await lifecycle.getActiveGenerationId(), null);
    assert.equal(
      first.normalizeKnowledgeRecord({
        id: 'normalized',
        question: 'Metadata parity',
        answer: 'Adapter normalization alias',
      }, 'learned').source,
      'learned',
    );
    await first.putRecords([{
      id: 'one',
      source: 'learned',
      question: 'Câu hỏi thế hệ một?',
      answer: 'Nội dung thế hệ một.',
      status: 'approved',
    }]);
    await lifecycle.markGenerationReady('g1', {
      expectedRecordCount: 1,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
      sourceCounts: { learned: 1 },
      checksum: await lifecycle.calculateGenerationChecksum('g1'),
    });
    await lifecycle.activateGeneration('g1');
    assert.equal(await lifecycle.getActiveGenerationId(), 'g1');
    await assert.rejects(
      first.putRecord({
        id: 'active-write',
        question: 'active generation is immutable',
        answer: 'must reject',
      }, { source: 'learned' }),
    );
    assert.equal(await first.getRecord('learned', 'active-write'), null);

    await lifecycle.createGeneration({ generationId: 'g2', parentGenerationId: 'g1', reason: 'restore' });
    const second = new GenerationKnowledgeRepository(database, 'g2');
    await second.putRecords([{
      id: 'two',
      source: 'learned',
      question: 'Câu hỏi thế hệ hai?',
      answer: 'Nội dung thế hệ hai.',
      status: 'approved',
    }]);
    await lifecycle.markGenerationReady('g2', {
      expectedRecordCount: 1,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
      sourceCounts: { learned: 1 },
      checksum: await lifecycle.calculateGenerationChecksum('g2'),
    });
    await lifecycle.activateGeneration('g2');
    assert.equal(await lifecycle.getActiveGenerationId(), 'g2');
    assert.equal((await lifecycle.getManifest('g1')).state, 'retained');
    await assert.rejects(
      first.putRecord({
        id: 'retained-write',
        question: 'retained generation is immutable',
        answer: 'must reject',
      }, { source: 'learned' }),
    );
    await assert.rejects(
      second.putRecord({
        id: 'active-second-write',
        question: 'active generation is immutable',
        answer: 'must reject',
      }, { source: 'learned' }),
    );
    assert.equal(await first.getRecord('learned', 'retained-write'), null);
    assert.equal(await second.getRecord('learned', 'active-second-write'), null);

    await assert.rejects(lifecycle.deleteGeneration('g2'), /active generation/);
    await lifecycle.rollbackGeneration('g1');
    assert.equal(await lifecycle.getActiveGenerationId(), 'g1');
    await assert.rejects(
      first.putRecord({
        id: 'rolled-back-active-write',
        question: 'rolled back active generation remains immutable',
        answer: 'must reject',
      }, { source: 'learned' }),
    );
    await assert.rejects(
      second.putRecord({
        id: 'rolled-back-retained-write',
        question: 'newly retained generation remains immutable',
        answer: 'must reject',
      }, { source: 'learned' }),
    );
    assert.equal(await first.getRecord('learned', 'rolled-back-active-write'), null);
    assert.equal(await second.getRecord('learned', 'rolled-back-retained-write'), null);
    assert.equal((await lifecycle.getManifest('g2')).state, 'retained');

    assert.equal(await lifecycle.deleteGeneration('g2'), true);
    assert.equal(await lifecycle.getManifest('g2'), null);
    assert.equal(await first.countRecords('learned'), 1);
    assert.equal(await lifecycle.deleteGeneration('g1').then(() => false, () => true), true);
  } finally {
    database.close();
    await new Promise((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = resolve;
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation lifecycle test database deletion was blocked.'));
    });
  }
});

test('ready generations reject repository mutations until activation', async () => {
  const databaseName = `demi-generation-ready-freeze-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  const lifecycle = new GenerationLifecycleManager(database);

  try {
    await lifecycle.createGeneration({ generationId: 'frozen-generation' });
    const repository = new GenerationKnowledgeRepository(database, 'frozen-generation');
    await repository.putRecords([{
      id: 'snapshot-record',
      source: 'learned',
      question: 'snapshot stays fixed',
      answer: 'verified before activation',
      status: 'approved',
    }]);
    await lifecycle.markGenerationReady('frozen-generation', {
      expectedRecordCount: 1,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
      sourceCounts: { learned: 1 },
      checksum: await lifecycle.calculateGenerationChecksum('frozen-generation'),
    });

    await assert.rejects(
      repository.putRecord({
        id: 'late-write',
        question: 'must not enter the ready snapshot',
        answer: 'late write',
      }, { source: 'learned' }),
    );
    await assert.rejects(
      repository.putRecords([{
        id: 'late-batch',
        source: 'learned',
        question: 'batch must not mutate ready snapshot',
        answer: 'late batch write',
      }]),
    );
    await assert.rejects(
      repository.replaceSource('learned', [{
        id: 'replacement',
        question: 'source replacement must not mutate ready snapshot',
        answer: 'late source replacement',
      }]),
    );
    await assert.rejects(repository.deleteRecord('learned', 'snapshot-record'));
    assert.equal(await repository.countRecords('learned'), 1);
    assert.equal(await repository.getRecord('learned', 'late-write'), null);
  } finally {
    database.close();
    await new Promise((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = resolve;
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Ready-generation test database deletion was blocked.'));
    });
  }
});

test('generation checksum mismatch freezes writes and can be safely revalidated', async () => {
  const databaseName = `demi-generation-checksum-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  const lifecycle = new GenerationLifecycleManager(database);
  const generationId = 'checksum-generation';

  try {
    await lifecycle.createGeneration({ generationId });
    const repository = new GenerationKnowledgeRepository(database, generationId);
    await repository.putRecords([{
      id: 'checksum-record',
      source: 'learned',
      question: 'Checksum source record',
      answer: 'The checksum must describe stored content.',
      status: 'approved',
    }]);

    await assert.rejects(lifecycle.markGenerationReady(generationId, {
      expectedRecordCount: 1,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
      sourceCounts: { learned: 1 },
      checksum: '0'.repeat(64),
    }), /checksum mismatch/i);
    assert.equal((await lifecycle.getManifest(generationId)).state, 'validating');
    await assert.rejects(repository.putRecord({
      id: 'late-checksum-write',
      question: 'A validating generation must be immutable',
      answer: 'This write must abort.',
    }, { source: 'learned' }));

    const ready = await lifecycle.markGenerationReady(generationId, {
      expectedRecordCount: 1,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
      sourceCounts: { learned: 1 },
    });
    assert.equal(ready.state, 'ready');
    assert.match(ready.checksum, /^[a-f0-9]{64}$/);
    assert.equal(await repository.getRecord('learned', 'late-checksum-write'), null);
  } finally {
    database.close();
    await new Promise((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = resolve;
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation checksum test database deletion was blocked.'));
    });
  }
});

test('generation normalization preserves already-qualified legacy pack IDs', () => {
  const record = normalizeGenerationRecord({
    id: 'starter:legacy-3',
    packId: 'starter',
    question: 'Pack question',
    answer: 'Pack answer',
  }, 'pack');
  assert.equal(record.id, 'starter:legacy-3');
});

test('legacy v13 knowledge migration resumes from a durable batch checkpoint', async () => {
  const databaseName = `demi-legacy-generation-migration-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => {
    const database = request.result;
    const knowledge = database.createObjectStore('knowledge', {
      keyPath: ['source', 'id'],
    });
    knowledge.createIndex('source', 'source', { unique: false });
    database.createObjectStore('knowledgeVersions', {
      keyPath: ['source', 'recordId', 'versionId'],
    });
    database.createObjectStore('knowledgeReviews', {
      keyPath: 'proposalId',
    });
    database.createObjectStore('metadata', { keyPath: 'key' });
    createGenerationStores({ database, transaction: request.transaction });
  };
  const database = await requestResult(request);
  const lifecycle = new GenerationLifecycleManager(database, { batchSize: 1 });
  const generationId = 'legacy-v13-checkpoint';
  const legacyRecords = [
    { source: 'learned', id: 'legacy-1', question: 'Legacy question one', answer: 'Legacy answer one', status: 'approved' },
    { source: 'custom', id: 'legacy-2', question: 'Legacy question two', answer: 'Legacy answer two', status: 'approved' },
    { source: 'pack', id: 'starter:legacy-3', packId: 'starter', question: 'Legacy question three', answer: 'Legacy answer three', status: 'approved' },
  ];
  const legacyVersions = [
    { source: 'learned', recordId: 'legacy-1', versionId: 'legacy-v1', content: { question: 'Legacy question one' }, status: 'active', createdAt: '2026-01-01T00:00:00.000Z', recordedAt: '2026-01-01T00:00:00.000Z' },
    { source: 'custom', recordId: 'legacy-2', versionId: 'legacy-v2', content: { question: 'Legacy question two' }, status: 'active', createdAt: '2026-01-01T00:00:00.000Z', recordedAt: '2026-01-01T00:00:00.000Z' },
  ];
  const legacyReviews = [
    { proposalId: 'legacy-review-1', source: 'learned', recordId: 'legacy-1', status: 'pending_review', originalRecord: legacyRecords[0], proposedRecord: { ...legacyRecords[0], answer: 'Proposed answer' }, basedOnVersionId: 'legacy-v1', createdAt: '2026-01-02T00:00:00.000Z' },
  ];

  try {
    const seed = database.transaction(
      ['knowledge', 'knowledgeVersions', 'knowledgeReviews'],
      'readwrite',
    );
    const seedDone = transactionResult(seed);
    for (const record of legacyRecords) seed.objectStore('knowledge').put(record);
    for (const version of legacyVersions) seed.objectStore('knowledgeVersions').put(version);
    for (const review of legacyReviews) seed.objectStore('knowledgeReviews').put(review);
    await seedDone;

    let interrupted = false;
    await assert.rejects(
      lifecycle.migrateLegacyKnowledgeSnapshot({
        generationId,
        onProgress: async (progress) => {
          if (!interrupted && progress.phase === 'records' && progress.copied === 1) {
            interrupted = true;
            const blockedWrite = createLegacyKnowledgeWriteTransaction(database, ['knowledge']);
            await assert.rejects(transactionResult(blockedWrite), /writes are paused/i);
            throw new Error('Simulated tab close after durable migration checkpoint.');
          }
        },
      }),
      /simulated tab close/i,
    );
    assert.equal(interrupted, true);
    assert.equal((await lifecycle.getManifest(generationId)).state, 'building');

    const changedSource = createLegacyKnowledgeWriteTransaction(database, ['knowledge']);
    const changedSourceDone = transactionResult(changedSource);
    changedSource.objectStore('knowledge').put({
      ...legacyRecords[0],
      answer: 'Updated after migration interruption',
    });
    await changedSourceDone;
    const migrated = await lifecycle.migrateLegacyKnowledgeSnapshot({ generationId });
    assert.equal(migrated.state, 'ready');
    assert.equal(migrated.recordCount, 3);
    assert.equal(migrated.versionCount, 2);
    assert.equal(migrated.reviewCount, 1);

    const repository = new GenerationKnowledgeRepository(database, generationId);
    assert.equal(await repository.countRecords('learned'), 1);
    assert.equal((await repository.getRecord('learned', 'legacy-1')).answer, 'Updated after migration interruption');
    assert.equal((await repository.getRecord('learned', 'legacy-1')).answer, 'Updated after migration interruption');
    assert.equal(await repository.countRecords('custom'), 1);
    assert.equal(await repository.countRecords('pack'), 1);
    assert.equal((await repository.getRecord('pack', 'starter:legacy-3')).question, 'Legacy question three');
    assert.equal((await repository.getVersions('learned', 'legacy-1')).length, 1);
    assert.equal((await repository.getReviewProposals({ status: 'pending_review' })).length, 1);

    const pointerBeforeActivation = await lifecycle.getActiveGenerationId();
    assert.equal(pointerBeforeActivation, null);
    await lifecycle.activateGeneration(generationId);
    assert.equal(await lifecycle.getActiveGenerationId(), generationId);
  } finally {
    database.close();
    await new Promise((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = resolve;
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Legacy migration test database deletion was blocked.'));
    });
  }
});

test('generation repository atomically replaces and deletes generation-scoped postings', async () => {
  const databaseName = `demi-generation-repository-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => {
    createGenerationStores({
      database: request.result,
      transaction: request.transaction,
    });
  };
  const database = await requestResult(request);

  try {
    const first = new GenerationKnowledgeRepository(database, 'generation-1');
    const second = new GenerationKnowledgeRepository(database, 'generation-2');
    await first.putRecords([{
      id: 'same-id',
      source: 'learned',
      question: 'hello stale token',
      answer: 'first version',
      aliases: ['greeting'],
      pretrainedVectorKeys: ['pretrained-old'],
      status: 'approved',
    }]);

    await first.putRecords([{
      id: 'same-id',
      source: 'learned',
      question: 'hello fresh token',
      answer: 'updated version',
      aliases: ['salutation'],
      pretrainedVectorKeys: ['pretrained-new'],
      status: 'approved',
    }]);
    await second.putRecords([{
      id: 'same-id',
      source: 'learned',
      question: 'hello other generation other token',
      answer: 'isolated',
      status: 'approved',
    }]);

    assert.equal((await first.getRecord('learned', 'same-id')).answer, 'updated version');
    assert.equal((await first.searchByToken('stale')).length, 0);
    assert.equal((await first.searchByToken('fresh')).length, 1);
    const queryPage = await first.getPage({ source: 'learned', query: 'fresh token', limit: 1 });
    assert.deepEqual(queryPage.records.map((record: Record<string, any>) => record.id), ['same-id']);
    const compatibilityRecords = await first.getKnowledgeRecordsByIds(['same-id'], { source: 'learned' });
    assert.deepEqual(compatibilityRecords.map((record: Record<string, any>) => record.id), ['same-id']);
    assert.equal(await first.countKnowledgeRecords('learned'), 1);
    const compatibilitySearch = await first.searchKnowledgeCandidates('fresh token', { source: 'learned' });
    assert.deepEqual(compatibilitySearch.map((record: Record<string, any>) => record.id), ['same-id']);
    const compatibilityPage = await first.getKnowledgePage({ source: 'learned', query: 'fresh token', limit: 1 });
    assert.deepEqual(compatibilityPage.records.map((record: Record<string, any>) => record.id), ['same-id']);
    const compatibilityList = await first.listKnowledgeRecords({ source: 'learned', query: 'fresh token', limit: 10 });
    assert.deepEqual(compatibilityList.records.map((record: Record<string, any>) => record.id), ['same-id']);

    assert.equal((await second.searchByToken('other')).length, 1);
    assert.equal((await second.searchByToken('fresh')).length, 0);
    assert.equal((await first.searchByToken('hello', { source: 'learned' })).length, 1);
    assert.equal((await first.searchByAlias('greeting')).length, 0);
    assert.equal((await first.searchByAlias('salutation')).length, 1);
    const oldVectorKeys = getOfflineVectorKeys('hello stale token first version greeting');
    const newVectorKeys = getOfflineVectorKeys('hello fresh token updated version salutation');
    const removedVectorKey = oldVectorKeys.find((key) => !newVectorKeys.includes(key));
    assert.ok(removedVectorKey, 'the replaced record must have at least one old-only vector key');
    assert.equal((await first.searchByVectorKey(removedVectorKey)).length, 0);
    assert.equal((await first.searchByVectorKey(newVectorKeys[0])).length, 1);
    assert.equal((await first.searchByPretrainedVectorKey('pretrained-old')).length, 0);
    assert.equal((await first.searchByPretrainedVectorKey('pretrained-new')).length, 1);
    assert.equal((await second.searchByAlias('salutation')).length, 0);
    assert.equal((await second.searchByVectorKey('vector-new')).length, 0);
    assert.equal((await second.searchByPretrainedVectorKey('pretrained-new')).length, 0);

    await first.putRecords([
      { id: 'a-pending', source: 'learned', question: 'approval filter pending a', answer: 'pending', status: 'pending_review' },
      { id: 'b-pending', source: 'learned', question: 'approval filter pending b', answer: 'pending', status: 'rejected' },
      { id: 'c-approved', source: 'learned', question: 'approval filter approved c', answer: 'approved', status: 'approved' },
      { id: 'd-approved', source: 'learned', question: 'approval filter approved d', answer: 'approved', status: 'approved' },
    ]);
    assert.deepEqual(
      (await first.searchByToken('approval', { approvedOnly: true, limit: 1 }))
        .map((record: Record<string, any>) => record.id),
      ['c-approved'],
      'approvedOnly must apply before the result limit, not after truncating postings',
    );

    await first.putVersions([{
      source: 'learned',
      recordId: 'same-id',
      versionId: 'delete-active-v1',
      content: { id: 'same-id', answer: 'updated version' },
      createdAt: '2026-01-01T00:00:00.000Z',
      recordedAt: '2026-01-01T00:00:00.000Z',
      status: 'active',
    }]);
    await first.deleteRecord('learned', 'same-id');
    assert.equal(await first.getRecord('learned', 'same-id'), null);
    assert.equal(
      (await first.getVersions('learned', 'same-id'))
        .find((version: { versionId?: string }) => version.versionId === 'delete-active-v1')?.status,
      'superseded',
      'deleting a record must close its active version just like the v13 repository',
    );
    assert.equal((await first.searchByToken('hello')).length, 0);
    assert.equal((await second.searchByToken('hello')).length, 1);
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation repository test database deletion was blocked.'));
    });
  }
});

test('generation hybrid search merges lexical and vector candidates without duplicates', async () => {
  const databaseName = `demi-generation-hybrid-search-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => {
    request.result.createObjectStore('metadata', { keyPath: 'key' });
    createGenerationStores({
      database: request.result,
      transaction: request.transaction,
    });
  };
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'hybrid-search-g1');
    await repository.setKnowledgeMetadata('pretrained-embedding-v1', { ready: false });
    assert.equal(await repository.searchPretrainedKnowledgeVectors('hello world'), null);
    await repository.putRecords([
      {
        id: 'hybrid-one',
        source: 'learned',
        question: 'hello world',
        answer: 'hello world',
        status: 'approved',
      },
    ]);
    const vectorCandidates = await repository.searchKnowledgeVectors('hello world');
    assert.deepEqual(
      vectorCandidates.map((item: { record: Record<string, any> }) => item.record.id),
      ['hybrid-one'],
    );
    const candidates = await repository.searchHybridCandidates('hello world');
    assert.deepEqual(candidates.map((record: Record<string, any>) => record.id), ['hybrid-one']);
    assert.deepEqual(
      (await repository.searchHybridCandidates('hello world', { maxCandidates: 1 }))
        .map((record: Record<string, any>) => record.id),
      ['hybrid-one'],
    );
    assert.deepEqual(
      await repository.searchHybridCandidates('hello world', { source: 'custom' }),
      [],
    );
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation hybrid search test database deletion was blocked.'));
    });
  }
});

test('generation pretrained vector search ranks quantized embeddings by source and score', async () => {
  const databaseName = `demi-generation-pretrained-search-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'pretrained-search-g1');
    const queryVector = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
    queryVector[0] = 1;
    const unrelatedVector = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
    unrelatedVector[1] = 1;
    const queryKeys = pretrainedEmbeddingKeys(queryVector);
    await repository.putRecords([
      {
        id: 'pretrained-learned',
        source: 'learned',
        question: 'matching learned',
        answer: 'same semantic vector',
        pretrainedEmbedding: quantizePretrainedEmbedding(queryVector),
        pretrainedVectorKeys: queryKeys,
        status: 'approved',
      },
      {
        id: 'pretrained-custom',
        source: 'custom',
        question: 'matching custom',
        answer: 'same semantic vector',
        pretrainedEmbedding: quantizePretrainedEmbedding(queryVector),
        pretrainedVectorKeys: queryKeys,
        status: 'approved',
      },
      {
        id: 'pretrained-pending',
        source: 'learned',
        question: 'pending match',
        answer: 'not approved',
        pretrainedEmbedding: quantizePretrainedEmbedding(queryVector),
        pretrainedVectorKeys: queryKeys,
        status: 'pending_review',
      },
      {
        id: 'pretrained-low-score',
        source: 'learned',
        question: 'unrelated',
        answer: 'orthogonal embedding',
        pretrainedEmbedding: quantizePretrainedEmbedding(unrelatedVector),
        pretrainedVectorKeys: queryKeys,
        status: 'approved',
      },
    ]);

    const results = await repository.searchPretrainedVectors(queryVector, {
      limit: 10,
      candidateLimit: 20,
      minScore: 0.99,
    });
    assert.deepEqual(results.map((item: { record: Record<string, any> }) => item.record.id), [
      'pretrained-custom',
      'pretrained-learned',
    ]);
    assert.ok(results.every((item: { score: number }) => item.score >= 0.99));

    const learnedOnly = await repository.searchPretrainedVectors(queryVector, {
      source: 'learned',
      limit: 10,
      minScore: 0.99,
    });
    assert.deepEqual(learnedOnly.map((item: { record: Record<string, any> }) => item.record.id), [
      'pretrained-learned',
    ]);
    await assert.rejects(
      repository.searchPretrainedVectors(new Float32Array(32)),
      /vector/i,
    );
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation pretrained search test database deletion was blocked.'));
    });
  }
});

test('generation offline vector search ranks indexed candidates and applies source and score filters', async () => {
  const databaseName = `demi-generation-vector-search-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'vector-search-g1');
    const vectorKeys = getOfflineVectorKeys('hello world', 12);
    await repository.putRecords([
      {
        id: 'vector-learned',
        source: 'learned',
        question: 'hello world',
        answer: 'hello world',
        vectorKeys,
        status: 'approved',
      },
      {
        id: 'vector-custom',
        source: 'custom',
        question: 'hello world',
        answer: 'hello world',
        vectorKeys,
        status: 'approved',
      },
      {
        id: 'vector-pending',
        source: 'learned',
        question: 'hello world',
        answer: 'hello world',
        vectorKeys,
        status: 'pending_review',
      },
      {
        id: 'vector-low-score',
        source: 'learned',
        question: 'goodbye moon',
        answer: 'different topic',
        vectorKeys,
        status: 'approved',
      },
    ]);

    const results = await repository.searchVectors('hello world', {
      limit: 10,
      candidateLimit: 20,
      minScore: 0.99,
    });
    assert.deepEqual(results.map((item: { record: Record<string, any> }) => item.record.id), [
      'vector-custom',
      'vector-learned',
    ]);
    assert.ok(results.every((item: { score: number }) => item.score >= 0.99));

    const learnedOnly = await repository.searchVectors('hello world', {
      source: 'learned',
      limit: 10,
      minScore: 0.99,
    });
    assert.deepEqual(learnedOnly.map((item: { record: Record<string, any> }) => item.record.id), [
      'vector-learned',
    ]);
    await assert.rejects(
      repository.searchVectors('hello world', { minScore: 1.01 }),
      /parameters/i,
    );
    assert.deepEqual(await repository.searchVectors('   '), []);
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation vector search test database deletion was blocked.'));
    });
  }
});

test('generation lexical candidate search preserves exact, alias, token, source, and approval ranking', async () => {
  const databaseName = `demi-generation-search-candidates-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'candidate-search-g1');
    await repository.putRecords([
      {
        id: 'same-id',
        source: 'custom',
        question: 'hello world',
        answer: 'custom response',
        aliases: ['custom greeting'],
        status: 'approved',
      },
      {
        id: 'same-id',
        source: 'learned',
        question: 'hello world',
        answer: 'learned response',
        aliases: ['learned greeting'],
        status: 'approved',
      },
      {
        id: 'alias-match',
        source: 'learned',
        question: 'greeting topic',
        answer: 'alias response',
        aliases: ['hello world'],
        status: 'approved',
      },
      {
        id: 'token-match',
        source: 'learned',
        question: 'unrelated topic',
        answer: 'hello world response',
        status: 'approved',
      },
      {
        id: 'pending-exact',
        source: 'learned',
        question: 'hello world',
        answer: 'pending response',
        status: 'pending_review',
      },
    ]);

    const candidates = await repository.searchCandidates('HELLO WORLD');
    assert.deepEqual(candidates.map((record: Record<string, any>) =>
      `${record.source}:${record.id}`
    ), [
      'learned:same-id',
      'learned:alias-match',
      'learned:token-match',
    ]);
    assert.deepEqual(
      (await repository.searchCandidates('hello world', { source: 'custom' }))
        .map((record: Record<string, any>) => `${record.source}:${record.id}`),
      ['custom:same-id'],
    );
    assert.deepEqual(
      (await repository.searchCandidates('hello world', { maxCandidates: 1 }))
        .map((record: Record<string, any>) => record.id),
      ['same-id'],
    );
    assert.deepEqual(await repository.searchCandidates('   '), []);
    await assert.rejects(
      repository.searchCandidates('hello', { maxIndexedTerms: 13 }),
      /limits/i,
    );
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation candidate search test database deletion was blocked.'));
    });
  }
});

test('generation single-record writes atomically maintain version history and all postings', async () => {
  const databaseName = `demi-generation-single-write-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'single-write-g1');
    const first = await repository.putRecord({
      id: 'single-entry',
      source: 'learned',
      question: 'First token question',
      answer: 'First answer',
      aliases: ['first alias'],
      pretrainedVectorKeys: ['first-pretrained'],
      status: 'approved',
    });
    assert.equal(first.generationId, 'single-write-g1');
    assert.equal((await repository.getVersions('learned', 'single-entry'))
      .filter((version: { status?: string }) => version.status === 'active').length, 1);

    await repository.putRecord({
      ...first,
      question: 'Second token question',
      answer: 'Second answer',
      aliases: ['second alias'],
      keywords: ['second alias'],
      pretrainedVectorKeys: ['second-pretrained'],
      updatedAt: '2026-01-02T00:00:00.000Z',
    });
    assert.equal((await repository.searchByToken('first')).length, 0);
    assert.equal((await repository.searchByToken('second')).length, 1);
    assert.equal((await repository.searchByAlias('first alias')).length, 0);
    assert.equal((await repository.searchByAlias('second alias')).length, 1);
    const firstVectorKey = getOfflineVectorKeys('First token question First answer first alias')[0];
    const secondVectorKey = getOfflineVectorKeys('Second token question Second answer second alias')[0];
    assert.equal((await repository.searchByVectorKey(firstVectorKey)).length, 0);
    assert.equal((await repository.searchByVectorKey(secondVectorKey)).length, 1);
    assert.equal((await repository.searchByPretrainedVectorKey('first-pretrained')).length, 0);
    assert.equal((await repository.searchByPretrainedVectorKey('second-pretrained')).length, 1);
    const versionsAfterUpdate = await repository.getVersions('learned', 'single-entry');
    assert.equal(versionsAfterUpdate.filter((version: { status?: string }) => version.status === 'active').length, 1);
    assert.equal(versionsAfterUpdate.filter((version: { status?: string }) => version.status === 'superseded').length, 1);

    await repository.putRecord({
      ...(await repository.getRecord('learned', 'single-entry')),
      updatedAt: '2026-01-03T00:00:00.000Z',
    });
    assert.equal((await repository.getVersions('learned', 'single-entry')).length, 2);
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation single-write test database deletion was blocked.'));
    });
  }
});

test('generation repository pins counts and paginated reads to one generation snapshot', async () => {
  const databaseName = `demi-generation-pages-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const first = new GenerationKnowledgeRepository(database, 'page-g1');
    const second = new GenerationKnowledgeRepository(database, 'page-g2');
    await first.putRecords([
      { id: 'a', source: 'learned', question: 'Question A', answer: 'A', status: 'approved' },
      { id: 'b', source: 'learned', question: 'Question B', answer: 'B', status: 'pending_review' },
      { id: 'c', source: 'learned', question: 'Question C', answer: 'C', status: 'approved' },
      { id: 'd', source: 'custom', question: 'Question D', answer: 'D', status: 'approved' },
    ]);
    await second.putRecords([
      { id: 'a', source: 'learned', question: 'Other generation', answer: 'other generation', status: 'approved' },
    ]);

    assert.equal(await first.countRecords(), 4);
    assert.equal(await first.countRecords('learned'), 3);
    assert.equal(await first.countRecords('custom'), 1);
    assert.equal(await second.countRecords(), 1);
    assert.deepEqual(
      (await first.getRecordsByIds(['a'])).map((record: { id: string }) => record.id),
      ['a'],
      'generation ID lookup defaults to the legacy learned source',
    );

    const page1 = await first.getPage({ source: 'learned', limit: 1 });
    assert.deepEqual(page1.records.map((record: { id: string }) => record.id), ['a']);
    assert.equal(page1.nextCursor, 'a');
    assert.equal(page1.hasMore, true);
    assert.equal(page1.generationId, 'page-g1');

    const page2 = await first.getPage({
      source: 'learned',
      afterId: page1.nextCursor,
      limit: 1,
    });
    assert.deepEqual(page2.records.map((record: { id: string }) => record.id), ['c']);
    assert.equal(page2.hasMore, false);
    assert.equal(page2.nextCursor, null);

    const allStatuses = await first.getPage({
      source: 'learned',
      limit: 3,
      approvedOnly: false,
    });
    assert.deepEqual(allStatuses.records.map((record: { id: string }) => record.id), ['a', 'b', 'c']);

    const listed = await first.listRecords({ source: 'learned', offset: 1, limit: 1 });
    assert.deepEqual(listed.records.map((record: { id: string }) => record.id), ['c']);
    assert.equal(listed.total, 2);
    assert.equal(listed.hasMore, false);
    assert.equal(listed.generationId, 'page-g1');
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation paging test database deletion was blocked.'));
    });
  }
});

test('generation repository replaces sources and packs with atomic postings and version transitions', async () => {
  const databaseName = `demi-generation-replacement-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'replacement-g1');
    await repository.putRecords([
      { id: 'source-a', source: 'learned', question: 'oldalpha source', answer: 'old A', status: 'approved' },
      { id: 'source-b', source: 'learned', question: 'oldbeta source', answer: 'old B', status: 'approved' },
      { id: 'pack-a', source: 'pack', packId: 'starter-pack', question: 'oldpackalpha', answer: 'old pack A', status: 'approved' },
      { id: 'pack-b', source: 'pack', packId: 'starter-pack', question: 'oldpackbeta', answer: 'old pack B', status: 'approved' },
      { id: 'pack-other', source: 'pack', packId: 'other-pack', question: 'otherpack', answer: 'other pack', status: 'approved' },
    ]);
    await repository.putVersions([
      ...['source-a', 'source-b', 'starter-pack:pack-a', 'starter-pack:pack-b'].map((recordId) => ({
        source: recordId.startsWith('starter-pack:') ? 'pack' : 'learned',
        recordId,
        versionId: `active-${recordId}`,
        content: { id: recordId, answer: 'old' },
        createdAt: '2026-01-01T00:00:00.000Z',
        recordedAt: '2026-01-01T00:00:00.000Z',
        status: 'active',
      })),
    ]);

    const sourceResult = await repository.replaceSource('learned', [
      { id: 'source-a', question: 'Source A updated', answer: 'new A', status: 'approved' },
      { id: 'source-c', question: 'Source C new', answer: 'new C', status: 'approved' },
    ]);
    assert.deepEqual(sourceResult, { written: 2 });
    assert.equal(await repository.getRecord('learned', 'source-b'), null);
    assert.equal((await repository.getRecord('learned', 'source-a')).answer, 'new A');
    assert.equal((await repository.searchByToken('oldalpha')).length, 0);
    assert.equal((await repository.searchByToken('updated', { source: 'learned' }))
      .some((record: Record<string, any>) => record.id === 'source-a'), true);
    assert.equal((await repository.getVersions('learned', 'source-a'))
      .filter((version: { status?: string }) => version.status === 'active').length, 1);
    assert.equal((await repository.getVersions('learned', 'source-b'))
      .find((version: { versionId?: string }) => version.versionId === 'active-source-b')?.status, 'superseded');

    const packResult = await repository.replacePack('starter-pack', [
      { id: 'pack-a', question: 'Pack A updated', answer: 'new pack A', status: 'approved' },
      { id: 'pack-c', question: 'Pack C new', answer: 'new pack C', status: 'approved' },
    ]);
    assert.deepEqual(packResult, { packId: 'starter-pack', written: 2 });
    assert.equal(await repository.getRecord('pack', 'starter-pack:pack-b'), null);
    assert.equal(await repository.getRecord('pack', 'starter-pack:pack-a') !== null, true);
    assert.equal((await repository.searchByToken('oldpackalpha')).length, 0);
    assert.equal((await repository.searchByToken('updated', { source: 'pack' }))
      .some((record: Record<string, any>) => record.id === 'starter-pack:pack-a'), true);
    assert.equal((await repository.searchByToken('otherpack')).length, 1);
    assert.equal((await repository.getVersions('pack', 'starter-pack:pack-b'))
      .find((version: { versionId?: string }) => version.versionId === 'active-starter-pack:pack-b')?.status, 'superseded');

    await repository.putRecords([{
      id: 'pack-unversioned',
      source: 'pack',
      packId: 'starter-pack',
      question: 'unversioned pack entry',
      answer: 'No history yet',
      status: 'approved',
    }]);
    assert.equal(await repository.removePack('starter-pack'), true);
    assert.equal(await repository.getRecord('pack', 'starter-pack:pack-a'), null);
    assert.equal(await repository.getRecord('pack', 'starter-pack:pack-c'), null);
    assert.equal((await repository.searchByToken('updated', { source: 'pack' }))
      .some((record: Record<string, any>) => record.id === 'starter-pack:pack-a'), false);
    assert.equal((await repository.getVersions('pack', 'starter-pack:pack-a'))
      .filter((version: { status?: string }) => version.status === 'active').length, 0);
    assert.equal((await repository.getVersions('pack', 'starter-pack:pack-unversioned')).length, 0);
    assert.equal((await repository.searchByToken('otherpack')).length, 1);
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation replacement test database deletion was blocked.'));
    });
  }
});

test('generation repository isolates version history and review proposals by generation', async () => {
  const databaseName = `demi-generation-history-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const first = new GenerationKnowledgeRepository(database, 'history-g1');
    const second = new GenerationKnowledgeRepository(database, 'history-g2');
    const version = {
      source: 'learned', recordId: 'entry-1', versionId: 'v1',
      content: { id: 'entry-1', answer: 'old' }, recordedAt: '2026-01-01T00:00:00.000Z',
      status: 'superseded',
    };
    const proposal = {
      proposalId: 'review-1', source: 'learned', recordId: 'entry-1',
      originalRecord: { id: 'entry-1', answer: 'old' },
      proposedRecord: { id: 'entry-1', answer: 'new' },
      basedOnVersionId: 'v1', status: 'pending_review',
      createdAt: '2026-01-02T00:00:00.000Z',
    };
    await first.putVersions([version]);
    await first.putReviewProposals([proposal]);
    assert.deepEqual(await first.getVersions('learned', 'entry-1'), [
      { ...version, generationId: 'history-g1' },
    ]);
    assert.equal((await first.getReviewProposals({ status: 'pending_review' })).length, 1);
    assert.equal((await first.getReviewProposals()).length, 1);
    assert.equal((await second.getVersions('learned', 'entry-1')).length, 0);
    assert.equal((await second.getReviewProposals()).length, 0);

    await first.updateReviewStatus('review-1', 'rejected', {
      reviewedAt: '2026-01-03T00:00:00.000Z',
    });
    assert.equal((await first.getReviewProposals({ status: 'rejected' }))[0].status, 'rejected');
    assert.equal((await first.getReviewProposals({ status: 'pending_review' })).length, 0);
    assert.equal((await first.getReviewProposals({ status: 'rejected' })).length, 1);
    assert.equal((await first.getReviewProposals()).length, 1);
    await assert.rejects(
      first.updateReviewStatus('review-1', 'accepted'),
      /Review proposal is not pending|aborted|abort/i,
    );
    await assert.rejects(first.putVersions([{ ...version, content: { answer: 'conflict' } }]));
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation history test database deletion was blocked.'));
    });
  }
});



test('generation repository pages and merges history without crossing generation boundaries', async () => {
  const databaseName = `demi-generation-history-pages-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const first = new GenerationKnowledgeRepository(database, 'history-page-g1');
    const second = new GenerationKnowledgeRepository(database, 'history-page-g2');
    const versions = [
      { source: 'learned', recordId: 'a', versionId: 'v1', content: { id: 'a' }, recordedAt: '2026-01-01T00:00:00.000Z', status: 'active' },
      { source: 'learned', recordId: 'b', versionId: 'v2', content: { id: 'b' }, recordedAt: '2026-01-02T00:00:00.000Z', status: 'active' },
    ];
    const reviews = [
      { proposalId: 'r1', source: 'learned', recordId: 'a', status: 'pending_review', createdAt: '2026-01-01T00:00:00.000Z' },
      { proposalId: 'r2', source: 'learned', recordId: 'b', status: 'rejected', createdAt: '2026-01-02T00:00:00.000Z' },
    ];
    await first.mergeHistory({ versions, reviews });
    await first.mergeHistory({ versions, reviews });
    assert.equal((await first.getVersions('learned', 'a')).length, 1);
    assert.equal((await first.getReviewProposals()).length, 2);
    assert.equal((await second.getVersionPage()).records.length, 0);
    assert.equal((await second.getReviewPage()).records.length, 0);

    const versionPage1 = await first.getVersionPage({ limit: 1 });
    assert.equal(versionPage1.records[0].versionId, 'v1');
    assert.equal(versionPage1.hasMore, true);
    const versionPage2 = await first.getVersionPage({
      afterKey: versionPage1.nextCursor,
      limit: 1,
    });
    assert.equal(versionPage2.records[0].versionId, 'v2');
    assert.equal(versionPage2.hasMore, false);

    const reviewPage1 = await first.getReviewPage({ limit: 1 });
    assert.equal(reviewPage1.records[0].proposalId, 'r1');
    assert.equal(reviewPage1.hasMore, true);
    const reviewPage2 = await first.getReviewPage({
      afterId: reviewPage1.nextCursor,
      limit: 1,
    });
    assert.equal(reviewPage2.records[0].proposalId, 'r2');
    assert.equal(reviewPage2.hasMore, false);

    await assert.rejects(first.mergeHistory({
      versions: [{ ...versions[0], content: { id: 'conflict' } }],
    }));
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation history paging test database deletion was blocked.'));
    });
  }
});

test('generation repository creates review proposals against the current record version', async () => {
  const databaseName = `demi-generation-review-create-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'review-create-g1');
    const current = {
      id: 'review-source',
      source: 'learned',
      question: 'Current question',
      answer: 'Current answer',
      tokens: ['current-token'],
      status: 'approved',
      updatedAt: '2026-01-01T00:00:00.000Z',
    };
    await repository.putRecords([current]);
    const proposal = await repository.createReviewProposal({
      recordId: current.id,
      proposedRecord: {
        question: 'Suggested question',
        answer: 'Suggested answer',
        tokens: ['suggested-token'],
      },
      similarity: Number.NaN,
    });
    assert.equal(proposal.source, 'learned');
    assert.equal(proposal.recordId, current.id);
    assert.equal(proposal.originalRecord.answer, current.answer);
    assert.equal(proposal.proposedRecord.id, current.id);
    assert.equal(proposal.proposedRecord.source, 'learned');
    assert.equal(proposal.proposedRecord.normalizedQuestion, 'suggested question');
    assert.equal(proposal.proposedRecord.tokens.includes('suggested'), true);
    assert.equal(proposal.similarity, null);
    assert.equal(proposal.status, 'pending_review');
    assert.ok(proposal.basedOnVersionId);
    assert.equal((await repository.getVersions('learned', current.id)).length, 1);
    assert.equal((await repository.getReviewProposals({ status: 'pending_review' })).length, 1);

    await assert.rejects(repository.createReviewProposal({
      recordId: 'missing-record',
      proposedRecord: { question: 'x', answer: 'y' },
    }));
    assert.equal((await repository.getReviewProposals()).length, 1);
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation review creation test database deletion was blocked.'));
    });
  }
});

test('accepts a generation review proposal atomically across records, postings, versions, and review status', async () => {
  const databaseName = `demi-generation-review-accept-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'review-accept-g1');
    const original = {
      id: 'reviewed-entry',
      source: 'learned',
      question: 'Old token question',
      answer: 'Old answer',
      aliases: ['old-alias'],
      vectorKeys: ['old-vector'],
      pretrainedVectorKeys: ['old-pretrained'],
      status: 'approved',
    };
    await repository.putRecords([original]);
    const storedOriginal = await repository.getRecord('learned', original.id);
    assert.equal((await repository.searchByToken('old')).length, 1);
    await repository.putVersions([{
      source: 'learned',
      recordId: original.id,
      versionId: 'review-base-v1',
      content: {
        id: original.id,
        source: 'learned',
        question: original.question,
        answer: original.answer,
        status: 'approved',
      },
      recordedAt: '2026-01-01T00:00:00.000Z',
      status: 'active',
    }]);
    await repository.putReviewProposals([{
      proposalId: 'review-accept-1',
      source: 'learned',
      recordId: original.id,
      originalRecord: storedOriginal,
      proposedRecord: {
        id: original.id,
        source: 'learned',
        question: 'New question',
        answer: 'New answer',
        aliases: ['new-alias'],
        pretrainedVectorKeys: ['new-pretrained'],
      },
      basedOnVersionId: 'review-base-v1',
      status: 'pending_review',
      createdAt: '2026-01-02T00:00:00.000Z',
    }]);

    await repository.acceptReviewProposal('review-accept-1', {
      reviewedAt: '2026-01-03T00:00:00.000Z',
    });
    assert.equal((await repository.getRecord('learned', original.id)).answer, 'New answer');
    assert.equal((await repository.searchByToken('old')).length, 0);
    assert.equal((await repository.searchByToken('new')).length, 1);
    assert.equal((await repository.searchByAlias('new alias')).length, 1);
    const newVectorKey = getOfflineVectorKeys('New question New answer new-alias')[0];
    assert.equal((await repository.searchByVectorKey(newVectorKey)).length, 1);
    assert.equal((await repository.searchByPretrainedVectorKey('new-pretrained')).length, 1);
    assert.equal((await repository.getReviewProposals({ status: 'accepted' })).length, 1);
    const versions = await repository.getVersions('learned', original.id);
    assert.equal(versions.some((version: { versionId?: string; status?: string }) => version.versionId === 'review-base-v1' && version.status === 'superseded'), true);
    assert.equal(versions.some((version: { status?: string; content?: { answer?: string } }) => version.status === 'active' && version.content?.answer === 'New answer'), true);

    const accepted = await repository.getRecord('learned', original.id);
    const activeVersion = versions.find((version: { status?: string }) => version.status === 'active');
    await repository.putReviewProposals([{
      proposalId: 'review-accept-unchanged',
      source: 'learned',
      recordId: original.id,
      originalRecord: accepted,
      proposedRecord: accepted,
      basedOnVersionId: activeVersion.versionId,
      status: 'pending_review',
      createdAt: '2026-01-04T00:00:00.000Z',
    }]);
    await repository.acceptReviewProposal('review-accept-unchanged', {
      reviewedAt: '2026-01-05T00:00:00.000Z',
    });
    const unchangedVersions = await repository.getVersions('learned', original.id);
    assert.equal(unchangedVersions.filter((version: { status?: string }) => version.status === 'active').length, 1);
    assert.equal(
      unchangedVersions.find((version: { status?: string }) => version.status === 'active').versionId,
      activeVersion.versionId,
    );
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation review acceptance test database deletion was blocked.'));
    });
  }
});

test('generation review acceptance rolls back record, postings, versions, and proposal on transaction abort', async () => {
  const databaseName = `demi-generation-review-rollback-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  const cryptoDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  try {
    const repository = new GenerationKnowledgeRepository(database, 'review-rollback-g1');
    const original = {
      id: 'rollback-entry',
      source: 'learned',
      question: 'Before token question',
      answer: 'Before answer',
      status: 'approved',
    };
    await repository.putRecords([original]);
    const storedOriginal = await repository.getRecord('learned', original.id);
    await repository.putVersions([{
      source: 'learned',
      recordId: original.id,
      versionId: 'collision-version',
      content: {
        id: original.id,
        source: 'learned',
        question: original.question,
        answer: original.answer,
        status: 'approved',
      },
      createdAt: '2026-01-01T00:00:00.000Z',
      recordedAt: '2026-01-01T00:00:00.000Z',
      status: 'active',
    }]);
    await repository.putReviewProposals([{
      proposalId: 'rollback-review',
      source: 'learned',
      recordId: original.id,
      originalRecord: storedOriginal,
      proposedRecord: { ...storedOriginal, answer: 'After answer', tokens: ['after-token'] },
      basedOnVersionId: 'collision-version',
      status: 'pending_review',
      createdAt: '2026-01-02T00:00:00.000Z',
    }]);

    Object.defineProperty(globalThis, 'crypto', {
      configurable: true,
      value: { randomUUID: () => 'collision-version' },
    });
    await assert.rejects(repository.acceptReviewProposal('rollback-review', {
      reviewedAt: '2026-01-03T00:00:00.000Z',
    }));

    assert.equal((await repository.getRecord('learned', original.id)).answer, 'Before answer');
    assert.equal((await repository.searchByToken('before')).length, 1);
    assert.equal((await repository.searchByToken('after')).length, 0);
    const versions = await repository.getVersions('learned', original.id);
    assert.equal(versions.length, 1);
    assert.equal(versions[0].versionId, 'collision-version');
    assert.equal(versions[0].status, 'active');
    assert.equal((await repository.getReviewProposals({ status: 'pending_review' })).length, 1);
    assert.equal((await repository.getReviewProposals({ status: 'accepted' })).length, 0);
  } finally {
    if (cryptoDescriptor) Object.defineProperty(globalThis, 'crypto', cryptoDescriptor);
    else Reflect.deleteProperty(globalThis, 'crypto');
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation review rollback test database deletion was blocked.'));
    });
  }
});

test('marks a changed generation review proposal stale without mutating its record or postings', async () => {
  const databaseName = `demi-generation-review-stale-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => createGenerationStores({
    database: request.result,
    transaction: request.transaction,
  });
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'review-stale-g1');
    const original = {
      id: 'stale-entry',
      source: 'learned',
      question: 'Original question',
      answer: 'Original answer',
      tokens: ['original-token'],
      status: 'approved',
    };
    await repository.putRecords([original]);
    const storedOriginal = await repository.getRecord('learned', original.id);
    await repository.putRecords([{
      ...original,
      answer: 'Concurrent update',
      tokens: ['concurrent-token'],
    }]);
    await repository.putReviewProposals([{
      proposalId: 'review-stale-1',
      source: 'learned',
      recordId: original.id,
      originalRecord: storedOriginal,
      proposedRecord: { ...original, answer: 'Proposed answer', tokens: ['proposed-token'] },
      status: 'pending_review',
    }]);

    const result = await repository.acceptReviewProposal('review-stale-1', {
      reviewedAt: '2026-01-03T00:00:00.000Z',
    });
    assert.deepEqual(result, { status: 'stale' });
    assert.equal((await repository.getRecord('learned', original.id)).answer, 'Concurrent update');
    assert.equal((await repository.searchByToken('concurrent')).length, 1);
    assert.equal((await repository.searchByToken('proposed')).length, 0);
    assert.equal((await repository.getReviewProposals({ status: 'stale' })).length, 1);
    assert.equal((await repository.getVersions('learned', original.id)).length, 0);
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation stale review test database deletion was blocked.'));
    });
  }
});

test('generation repository rejects duplicate identities within one write batch', async () => {
  const databaseName = `demi-generation-duplicates-${Date.now()}-${Math.random()}`;
  const request = indexedDB.open(databaseName, 1);
  request.onupgradeneeded = () => {
    createGenerationStores({
      database: request.result,
      transaction: request.transaction,
    });
  };
  const database = await requestResult(request);
  try {
    const repository = new GenerationKnowledgeRepository(database, 'generation-1');
    await assert.rejects(repository.putRecords([
      { id: 'duplicate', source: 'learned', question: 'Duplicate one', answer: 'one' },
      { id: 'duplicate', source: 'learned', question: 'Duplicate two', answer: 'two' },
    ]), /Duplicate record identity/);
    assert.equal(await repository.getRecord('learned', 'duplicate'), null);
  } finally {
    database.close();
    await new Promise<void>((resolve, reject) => {
      const deletion = indexedDB.deleteDatabase(databaseName);
      deletion.onsuccess = () => resolve();
      deletion.onerror = () => reject(deletion.error);
      deletion.onblocked = () => reject(new Error('Generation duplicate test database deletion was blocked.'));
    });
  }
});


// Lazy-loading checks share the main Node test suite to keep repository files lean.
const modules = [
  './infrastructure/workers/llm.worker.js',
  './engines/retrieval/pretrainedEmbedding.js',
];

for (const path of modules) {
  test(`${path} defers Transformers until runtime initialization`, async () => {
    const source = await readFile(new URL(path, import.meta.url), 'utf8');

    assert.doesNotMatch(
      source,
      /^\s*import\s+(?:\{[^}]*\}|[\w$]+)\s+from\s+['"]@huggingface\/transformers['"]/m,
      'Transformers must not be part of the module eager dependency graph'
    );
    assert.match(
      source,
      /import\(['"]@huggingface\/transformers['"]\)/,
      'Transformers must be loaded with a dynamic import when the feature is requested'
    );
    assert.match(
      source,
      /transformersPromise\s*\?\?=/,
      'Concurrent callers must share one in-flight runtime initialization'
    );
    assert.match(
      source,
      /transformersPromise\s*=\s*null/,
      'A rejected initialization must be retryable'
    );
  });
}


test('uses the pinned Qwen2.5 Instruct model and clears the retired Qwen3 cache', async () => {
  const catalog = await readFile(new URL('./engines/llm/modelCatalog.js', import.meta.url), 'utf8');
  const worker = await readFile(new URL('./infrastructure/workers/llm.worker.js', import.meta.url), 'utf8');
  const learningFeature = await readFile(new URL('./features/learning/learningFeature.jsx', import.meta.url), 'utf8');

  assert.match(catalog, /onnx-community\/Qwen2\.5-0\.5B-Instruct/);
  assert.doesNotMatch(catalog, /DEFAULT_MODEL_ID = ['"]onnx-community\/Qwen3-0\.6B-ONNX/);
  assert.match(catalog, /LEGACY_LLM_MODELS/);
  assert.match(catalog, /onnx-community\/Qwen3-0\.6B-ONNX/);
  assert.match(worker, /\.\.\.LEGACY_LLM_MODELS/);
  assert.match(worker, /clear_pipeline_cache/);
  assert.equal(learningFeature.includes('Gỡ cache Qwen3-0.6B cũ cùng mô hình hội thoại hiện tại'), true);
  assert.match(learningFeature, /Gỡ model \+ cache Qwen3 cũ/);
});

describe('generation parity matrix across public database APIs', () => {
  async function runApiGroupWorkload() {
    await putKnowledgeRecords([
      {
        id: 'bulk-1',
        question: 'Hàm async hoạt động thế nào?',
        answer: 'Trả về Promise và hỗ trợ await.',
        aliases: ['async promise'],
        keywords: ['async', 'promise'],
      },
      {
        id: 'bulk-2',
        question: 'IndexedDB là gì?',
        answer: 'Cơ sở dữ liệu đối tượng cục bộ trong trình duyệt.',
        aliases: ['trình duyệt db'],
        keywords: ['indexeddb', 'storage'],
      },
    ], { source: 'bundled', conflictPolicy: 'replace' });

    const skippedBulk = await putKnowledgeRecords([
      {
        id: 'bulk-1',
        question: 'Should be skipped',
        answer: 'Should not overwrite existing bundled record.',
      },
      {
        id: 'bulk-3',
        question: 'Web Worker dùng làm gì?',
        answer: 'Chạy tác vụ nặng ở luồng nền.',
        keywords: ['worker'],
      },
    ], { source: 'bundled', conflictPolicy: 'skip' });

    await putKnowledgeRecord({
      id: 'learned-1',
      question: 'Demi lưu trữ cục bộ ở đâu?',
      answer: 'Trong IndexedDB v1.',
      aliases: ['lưu trữ demi'],
      keywords: ['indexeddb', 'local'],
    }, { source: 'learned' });
    await putKnowledgeRecord({
      id: 'learned-1',
      question: 'Demi lưu trữ cục bộ ở đâu?',
      answer: 'Trong IndexedDB v2 với lịch sử phiên bản.',
      aliases: ['lưu trữ demi'],
      keywords: ['indexeddb', 'local'],
    }, { source: 'learned' });
    await putKnowledgeRecord({
      id: 'learned-2',
      question: 'Bài học thứ hai',
      answer: 'Nội dung học thứ hai.',
      keywords: ['indexeddb', 'thứ hai'],
    }, { source: 'learned' });

    await replaceKnowledgeSource('custom', [
      { id: 'custom-a', question: 'Tùy chỉnh Alpha?', answer: 'Câu trả lời Alpha.', keywords: ['alpha'] },
      { id: 'custom-b', question: 'Tùy chỉnh Beta?', answer: 'Câu trả lời Beta.', keywords: ['beta'] },
    ]);
    await replaceKnowledgePack('pack.Parity', [
      { id: 'item-1', question: 'Gói parity một?', answer: 'Nội dung gói một.', keywords: ['parity'] },
      { id: 'item-2', question: 'Gói parity hai?', answer: 'Nội dung gói hai.', keywords: ['parity'] },
    ]);
    await replaceKnowledgePack('pack.Parity', [
      { id: 'item-2', question: 'Gói parity hai cập nhật?', answer: 'Nội dung gói hai mới.', keywords: ['parity'] },
    ]);

    const byIds = (await getKnowledgeRecordsByIds(['learned-2', 'learned-1', 'missing'], { source: 'learned' }))
      .map((r: Record<string, any>) => `${r.source}:${r.id}:${r.answer}`);

    const page1 = await getKnowledgePage({ source: 'bundled', limit: 2 });
    const page2 = await getKnowledgePage({ source: 'bundled', afterId: page1.nextCursor, limit: 2 });
    const filteredPage = await getKnowledgePage({ source: 'bundled', limit: 5, query: 'indexeddb' });
    const listed = await listKnowledgeRecords({ source: 'bundled', offset: 1, limit: 1 });
    const listedFiltered = await listKnowledgeRecords({ source: 'bundled', offset: 0, limit: 5, query: 'worker' });

    const counts = {
      total: await countKnowledgeRecords(null),
      bundled: await countKnowledgeRecords('bundled'),
      custom: await countKnowledgeRecords('custom'),
      learned: await countKnowledgeRecords('learned'),
      pack: await countKnowledgeRecords('pack'),
    };

    const candidates = (await searchKnowledgeCandidates('lưu trữ demi', { maxCandidates: 10 }))
      .map((r: Record<string, any>) => `${r.source}:${r.id}`);
    const vectors = (await searchKnowledgeVectors('cơ sở dữ liệu trình duyệt', { source: 'bundled', limit: 5 }))
      .map((item: { record: Record<string, any> }) => `${item.record.source}:${item.record.id}`);
    const hybrid = (await searchKnowledgeHybridCandidates('indexeddb', { maxCandidates: 10, source: 'bundled' }))
      .map((r: Record<string, any>) => `${r.source}:${r.id}`);

    // Review proposals: reject, accept, stale
    const pReject = await createKnowledgeReviewProposal({
      recordId: 'learned-2',
      source: 'learned',
      proposedRecord: { question: 'Bài học thứ hai', answer: 'Đề xuất bị từ chối.' },
      similarity: 0.9,
    });
    const rReject = await resolveKnowledgeReviewProposal(pReject.proposalId, 'reject');

    const pAccept = await createKnowledgeReviewProposal({
      recordId: 'learned-1',
      source: 'learned',
      proposedRecord: {
        question: 'Demi lưu trữ cục bộ ở đâu?',
        answer: 'Trong IndexedDB thế hệ mới.',
        aliases: ['lưu trữ demi'],
      },
      similarity: 0.95,
    });
    const pStale = await createKnowledgeReviewProposal({
      recordId: 'learned-1',
      source: 'learned',
      proposedRecord: { question: 'Demi lưu trữ cục bộ ở đâu?', answer: 'Đề xuất sẽ cũ.' },
      similarity: 0.8,
    });
    const rAccept = await resolveKnowledgeReviewProposal(pAccept.proposalId, 'accept');
    const rStale = await resolveKnowledgeReviewProposal(pStale.proposalId, 'accept');

    await mergeKnowledgeHistory({
      versions: [{
        source: 'learned',
        recordId: 'learned-2',
        versionId: 'merged-v-0',
        content: { id: 'learned-2', source: 'learned', question: 'Bài học thứ hai', answer: 'Bản ghép' },
        createdAt: '2026-01-01T00:00:00.000Z',
        recordedAt: '2026-01-01T00:00:00.000Z',
        status: 'superseded',
      }],
    });

    const versionsLearned1 = await getKnowledgeVersions('learned', { source: 'learned' }).catch(() => []);
    void versionsLearned1;
    const vTimeline = (await getKnowledgeVersions('learned-1', { source: 'learned' }))
      .map((v: Record<string, any>) => `${v.status}:${v.content.answer}`);
    const vPage = await getKnowledgeVersionPage({ limit: 20 });
    const pendingReviews = await getKnowledgeReviewProposals({ status: 'pending_review' });
    const acceptedReviews = await getKnowledgeReviewProposals({ status: 'accepted' });
    const reviewPage = await getKnowledgeReviewPage({ limit: 20 });

    await deleteKnowledgeRecord('learned-2', { source: 'learned' });
    await removeKnowledgePack('pack.Parity');
    const postDeleteCounts = {
      total: await countKnowledgeRecords(null),
      learned: await countKnowledgeRecords('learned'),
      pack: await countKnowledgeRecords('pack'),
    };
    const deletedVersions = (await getKnowledgeVersions('learned-2', { source: 'learned' }))
      .map((v: Record<string, any>) => v.status);

    await setKnowledgeMetadata('parity-user-pref', { theme: 'dark' });
    const metaVal = await getKnowledgeMetadata('parity-user-pref');
    await assert.rejects(
      setKnowledgeMetadata(GENERATION_CUTOVER_KEY, { mode: 'generation' }),
      /reserved for database lifecycle management/i,
    );

    return {
      skippedBulk,
      byIds,
      page1Ids: page1.records.map((r: Record<string, any>) => r.id),
      page1HasMore: page1.hasMore,
      page2Ids: page2.records.map((r: Record<string, any>) => r.id),
      page2HasMore: page2.hasMore,
      filteredPageIds: filteredPage.records.map((r: Record<string, any>) => r.id),
      listedIds: listed.records.map((r: Record<string, any>) => r.id),
      listedTotal: listed.total,
      listedFilteredIds: listedFiltered.records.map((r: Record<string, any>) => r.id),
      counts,
      candidates,
      vectors,
      hybrid,
      rReject,
      rAcceptStatus: rAccept?.status,
      rAcceptAnswer: rAccept?.status === 'accepted' ? rAccept.record.answer : null,
      rStale,
      vTimeline,
      vPageCount: vPage.records.length,
      pendingCount: pendingReviews.length,
      acceptedCount: acceptedReviews.length,
      reviewPageStatuses: reviewPage.records.map((r: Record<string, any>) => r.status).sort(),
      postDeleteCounts,
      deletedVersions,
      metaVal,
    };
  }

  test('active generation mode produces exact behavioral parity with legacy v13 across all API groups', async () => {
    await deleteKnowledgeDatabase();
    const legacySnapshot = await runApiGroupWorkload();

    await deleteKnowledgeDatabase();
    const database = await openKnowledgeDatabase();
    const lifecycle = new GenerationLifecycleManager(database);
    await lifecycle.createGeneration({ generationId: 'parity-gen-1', reason: 'parity-test' });
    await lifecycle.markGenerationReady('parity-gen-1', {
      expectedRecordCount: 0,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
    });
    await enableGenerationCutover({ generationId: 'parity-gen-1', dualWriteLegacy: false });
    const generationSnapshot = await runApiGroupWorkload();

    assert.deepEqual(generationSnapshot, legacySnapshot);
    await disableGenerationCutover();
  });
});

describe('dual-write migration, cutover, rollback, and 10-scenario recovery matrix', () => {
  beforeEach(async () => {
    await deleteKnowledgeDatabase();
  });

  test('dual-write migration reconciles concurrent mutations with exact versionIds and live dualWriteLegacy sync', async () => {
    await putKnowledgeRecords([
      { id: 'base-1', question: 'Câu gốc một?', answer: 'Đáp án gốc một.' },
      { id: 'base-2', question: 'Câu gốc hai?', answer: 'Đáp án gốc hai.' },
    ], { source: 'learned' });
    await putKnowledgeRecord({
      id: 'to-update',
      question: 'Sẽ cập nhật khi đang migrate?',
      answer: 'Giá trị ban đầu.',
    }, { source: 'learned' });
    await putKnowledgeRecord({
      id: 'to-delete',
      question: 'Sẽ xóa khi đang migrate?',
      answer: 'Bị xóa trong phase 2.',
    }, { source: 'learned' });
    const pConcurrent = await createKnowledgeReviewProposal({
      recordId: 'to-update',
      source: 'learned',
      proposedRecord: { question: 'Sẽ cập nhật khi đang migrate?', answer: 'Đã duyệt đồng thời.' },
    });

    const database = await openKnowledgeDatabase();
    const lifecycle = new GenerationLifecycleManager(database, { batchSize: 1 });
    let injectedConcurrentWrites = false;
    const result = await lifecycle.migrateLegacyWithDualWrite({
      generationId: 'gen-dw-sync',
      activate: false,
      checkQuota: false,
      onProgress: async () => {
        if (injectedConcurrentWrites) return;
        injectedConcurrentWrites = true;
        await resolveKnowledgeReviewProposal(pConcurrent.proposalId, 'accept');
        await putKnowledgeRecord({
          id: 'concurrent-new',
          question: 'Mục mới ghi đồng thời?',
          answer: 'Không được phép mất.',
        }, { source: 'learned' });
        await deleteKnowledgeRecord('to-delete', { source: 'learned' });
        await replaceKnowledgePack('pack.Concurrent', [
          { id: 'cp-1', question: 'Gói đồng thời?', answer: 'Có mặt sau migration.' },
        ]);
      },
    });

    assert.equal(injectedConcurrentWrites, true);
    assert.ok(result.replayedEntries >= 4);

    // Enable cutover with dualWriteLegacy: true
    const cutover = await enableGenerationCutover({
      generationId: 'gen-dw-sync',
      dualWriteLegacy: true,
    });
    assert.equal(cutover.cutover.mode, 'generation');
    assert.equal(cutover.cutover.dualWriteLegacy, true);

    const parityBeforeLive = await verifyShadowParity({ sampleQuery: 'Mục mới ghi đồng thời?' });
    assert.equal(parityBeforeLive.inSync, true);

    // Exact versionId parity check for 'to-update' (which had a baseline + accepted version created during Phase 2)
    const genVersions = await getKnowledgeVersions('to-update', { source: 'learned' });
    const legacyVersions = await getKnowledgeVersions('to-update', { source: 'learned', bypassGenerationRouting: true });
    assert.deepEqual(
      genVersions.map((v: Record<string, any>) => ({ versionId: v.versionId, status: v.status, answer: v.content.answer })),
      legacyVersions.map((v: Record<string, any>) => ({ versionId: v.versionId, status: v.status, answer: v.content.answer })),
    );

    // Further writes under active cutover + dualWriteLegacy keep legacy & generation identical including versionIds
    await putKnowledgeRecord({
      id: 'live-dw-1',
      question: 'Ghi trực tiếp khi dual-write bật?',
      answer: 'Lần 1.',
    }, { source: 'learned' });
    await putKnowledgeRecord({
      id: 'live-dw-1',
      question: 'Ghi trực tiếp khi dual-write bật?',
      answer: 'Lần 2.',
    }, { source: 'learned' });
    const liveProp = await createKnowledgeReviewProposal({
      recordId: 'live-dw-1',
      source: 'learned',
      proposedRecord: { question: 'Ghi trực tiếp khi dual-write bật?', answer: 'Lần 3 qua review.' },
    });
    await resolveKnowledgeReviewProposal(liveProp.proposalId, 'accept');

    const parityAfterLive = await verifyShadowParity({ sampleQuery: 'Ghi trực tiếp khi dual-write bật?' });
    assert.equal(parityAfterLive.inSync, true);

    const liveGenVers = await getKnowledgeVersions('live-dw-1', { source: 'learned' });
    const liveLegacyVers = await getKnowledgeVersions('live-dw-1', { source: 'learned', bypassGenerationRouting: true });
    assert.equal(liveGenVers.length, 3);
    assert.deepEqual(
      liveGenVers.map((v: Record<string, any>) => v.versionId),
      liveLegacyVers.map((v: Record<string, any>) => v.versionId),
    );
    const liveGenRevs = await getKnowledgeReviewProposals({ status: 'accepted' });
    const liveLegacyRevs = await getKnowledgeReviewProposals({ status: 'accepted', bypassGenerationRouting: true });
    assert.deepEqual(
      liveGenRevs.map((r: Record<string, any>) => ({ id: r.proposalId, status: r.status })),
      liveLegacyRevs.map((r: Record<string, any>) => ({ id: r.proposalId, status: r.status })),
    );
  });

  async function buildStreamBlob(records: Array<Record<string, any>>) {
    const encoder = new TextEncoder();
    const lines: string[] = [];
    lines.push(JSON.stringify({
      type: 'header',
      format: 'demi-knowledge-stream',
      version: 2,
      createdAt: new Date().toISOString(),
      chunkSize: 1000,
      sources: ['bundled', 'custom', 'learned', 'pack'],
      includesHistory: true,
    }));
    const payload = JSON.stringify(records);
    const digest = await globalThis.crypto.subtle.digest('SHA-256', encoder.encode(payload));
    const checksum = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
    const chainInput = `${'0'.repeat(64)}:0:${checksum}`;
    const chainDigest = await globalThis.crypto.subtle.digest('SHA-256', encoder.encode(chainInput));
    const chain = [...new Uint8Array(chainDigest)].map((b) => b.toString(16).padStart(2, '0')).join('');
    lines.push(JSON.stringify({ type: 'chunk', index: 0, count: records.length, checksum, chain, records }));
    lines.push(JSON.stringify({ type: 'end', chunks: 1, records: records.length, rootChecksum: chain }));
    return new Blob([lines.join('\n') + '\n'], { type: 'application/x-ndjson' });
  }

  test('recovery matrix: quota failure, tx abort, corrupt checksum, duplicate keys, cleanup, snapshot conflict, rollback, and bootstrap fallback', async () => {
    // 1. Seed initial legacy + migrate to active generation g1 with history & pending reviews
    await putKnowledgeRecord({
      id: 'initial-1',
      question: 'Bản ghi đầu tiên?',
      answer: 'Giá trị thế hệ g1.',
    }, { source: 'learned' });
    const p1 = await createKnowledgeReviewProposal({
      recordId: 'initial-1',
      source: 'learned',
      proposedRecord: { question: 'Bản ghi đầu tiên?', answer: 'Chờ duyệt ở g1.' },
    });
    await enableGenerationCutover({ useDualWrite: false, dualWriteLegacy: false });
    const initialStatus = await getGenerationCutoverStatus();
    const gen1Id = initialStatus.cutover.activeGenerationId!;
    assert.ok(gen1Id);

    // 2. Scenario 1: QuotaExceededError leaves active generation g1 intact & removes failed candidate
    const originalStorage = globalThis.navigator?.storage;
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        ...(globalThis.navigator || {}),
        storage: {
          estimate: async () => ({ quota: 1000, usage: 990 }),
        },
      },
    });
    try {
      const smallBlob = await buildStreamBlob([
        { id: 'quota-fail', source: 'learned', question: 'Sẽ thiếu dung lượng?', answer: 'Không được commit.' },
      ]);
      await assert.rejects(
        restoreKnowledgeStreamToGeneration(smallBlob),
        (err: Error) => err.name === 'QuotaExceededError',
      );
    } finally {
      Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: { ...(globalThis.navigator || {}), storage: originalStorage },
      });
    }
    assert.equal((await getGenerationCutoverConfig()).activeGenerationId, gen1Id);
    assert.equal(await countKnowledgeRecords('learned'), 1);

    // 3. Scenario 2: Transaction abort during activation preserves prior active pointer
    const database = await openKnowledgeDatabase();
    const lifecycle = new GenerationLifecycleManager(database);
    const originalPut = globalThis.IDBObjectStore.prototype.put;
    await lifecycle.createGeneration({ generationId: 'abort-target', reason: 'abort-test' });
    await lifecycle.markGenerationReady('abort-target', {
      expectedRecordCount: 0,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
    });
    let injectedAbort = false;
    globalThis.IDBObjectStore.prototype.put = function (...args: unknown[]) {
      const req = originalPut.apply(this, args as [unknown, IDBValidKey?]);
      if (this.name === 'metadata' && !injectedAbort) {
        injectedAbort = true;
        queueMicrotask(() => {
          try { this.transaction.abort(); } catch { /* ignore */ }
        });
      }
      return req;
    };
    try {
      await assert.rejects(
        enableGenerationCutover({ generationId: 'abort-target' }),
      );
    } finally {
      globalThis.IDBObjectStore.prototype.put = originalPut;
    }
    assert.equal((await getGenerationCutoverConfig()).activeGenerationId, gen1Id);
    assert.equal((await lifecycle.getManifest('abort-target'))?.state, 'ready');
    await lifecycle.deleteGeneration('abort-target');

    // 4. Scenario 3 & 4: Corrupt checksum and duplicate keys leave active generation untouched
    const corruptText = [
      JSON.stringify({
        type: 'header', format: 'demi-knowledge-stream', version: 2,
        createdAt: new Date().toISOString(), chunkSize: 1000,
        sources: ['bundled', 'custom', 'learned', 'pack'], includesHistory: true,
      }),
      JSON.stringify({
        type: 'chunk', index: 0, count: 1,
        checksum: 'f'.repeat(64), chain: 'e'.repeat(64),
        records: [{ id: 'bad', source: 'learned', question: 'Hỏng?', answer: 'Checksum sai.' }],
      }),
      JSON.stringify({ type: 'end', chunks: 1, records: 1, rootChecksum: 'e'.repeat(64) }),
    ].join('\n');
    await assert.rejects(
      restoreKnowledgeStreamToGeneration(new Blob([corruptText])),
      /Checksum chunk/i,
    );
    const dupBlob = await buildStreamBlob([
      { id: 'dup', source: 'learned', question: 'Trùng?', answer: 'Một.' },
      { id: 'dup', source: 'learned', question: 'Trùng?', answer: 'Hai.' },
    ]);
    await assert.rejects(
      restoreKnowledgeStreamToGeneration(dupBlob),
      /Duplicate record identity/i,
    );
    assert.equal((await getGenerationCutoverConfig()).activeGenerationId, gen1Id);

    // 5. Scenario 5: Successful streaming generation restore creates g2, retains g1, preserves broadcasts, and supports explicit rollback
    const events: Array<Record<string, any>> = [];
    const unsubscribe = onGenerationChange((evt: Record<string, any>) => events.push(evt));
    const validG2Blob = await buildStreamBlob([
      { id: 'restored-2', source: 'learned', question: 'Bản ghi thế hệ hai?', answer: 'Dữ liệu g2.' },
    ]);
    const restoredG2 = await restoreKnowledgeStreamToGeneration(validG2Blob, {
      replaceSources: ['learned'],
      retainCount: 1,
    });
    assert.equal(restoredG2.committed, true);
    assert.equal((await getGenerationCutoverConfig()).activeGenerationId, restoredG2.generationId);
    assert.equal((await lifecycle.getManifest(gen1Id))?.state, 'retained');
    assert.equal(events.some((e) => e.generationId === restoredG2.generationId), true);

    // Scenario 7: Multi-tab snapshot conflict throws GENERATION_CHANGED on pinned pagination
    const g2FirstPage = await getKnowledgePage({
      source: 'learned',
      limit: 1,
      expectedGenerationId: restoredG2.generationId,
      expectedPointerRevision: restoredG2.pointerRevision,
    });
    assert.equal(g2FirstPage.records[0].id, 'restored-2');

    // Scenario 9 (part A): Explicit rollback restores exact prior records, counts, versions, and reviews
    const rolledBack = await rollbackActiveGeneration(gen1Id);
    assert.equal(rolledBack.activeGenerationId, gen1Id);
    assert.equal((await getKnowledgeRecordsByIds(['initial-1'], { source: 'learned' }))[0].answer, 'Giá trị thế hệ g1.');
    assert.equal((await getKnowledgeVersions('initial-1', { source: 'learned' })).length, 1);
    assert.equal((await getKnowledgeReviewProposals({ status: 'pending_review' }))[0].proposalId, p1.proposalId);

    // Using stale revision from g2 rejects cleanly with GENERATION_CHANGED
    await assert.rejects(
      getKnowledgePage({
        source: 'learned',
        limit: 1,
        expectedGenerationId: restoredG2.generationId,
        expectedPointerRevision: restoredG2.pointerRevision,
      }),
      (err: Error & { code?: string }) => err.code === 'GENERATION_CHANGED',
    );
    // Active write fence rejects stale expectedPointerRevision
    const staleWriteRepo = new GenerationKnowledgeRepository(database, restoredG2.generationId, {
      allowActiveWrites: true,
      expectedPointerRevision: restoredG2.pointerRevision,
    });
    await assert.rejects(
      staleWriteRepo.putRecord({ id: 'stale-write', question: 'Quá hạn?', answer: 'Phải từ chối.' }, { source: 'learned' }),
    );
    unsubscribe();

    // 6. Scenario 6 & 8: Interrupted building/validating restore generation + stale dual-write marker cleanup preserves active & retained
    await lifecycle.createGeneration({ generationId: 'stale-validating', reason: 'staged-restore', createdAt: '2020-01-01T00:00:00.000Z' });
    const staleValidatingTx = database.transaction('knowledgeGenerations', 'readwrite');
    const staleValidatingDone = transactionResult(staleValidatingTx);
    const staleManReq = staleValidatingTx.objectStore('knowledgeGenerations').get('stale-validating');
    staleManReq.onsuccess = () => {
      staleValidatingTx.objectStore('knowledgeGenerations').put({ ...staleManReq.result, state: 'validating' });
    };
    await staleValidatingDone;

    const dwTx = database.transaction('metadata', 'readwrite');
    const dwDone = transactionResult(dwTx);
    dwTx.objectStore('metadata').put({
      key: LEGACY_KNOWLEDGE_DUAL_WRITE_KEY,
      value: { generationId: 'stale-validating', active: true, startedAt: '2020-01-01T00:00:00.000Z' },
      updatedAt: '2020-01-01T00:00:00.000Z',
    });
    await dwDone;

    const cleaned = await cleanupIncompleteKnowledgeRestores({ olderThanMs: 1000 });
    assert.ok(cleaned >= 1);
    assert.equal(await lifecycle.getManifest('stale-validating'), null);
    assert.ok(await lifecycle.getManifest(gen1Id));
    assert.ok(await lifecycle.getManifest(restoredG2.generationId));

    // Also verify interrupted legacy migration recopy on source-revision drift
    const dwInterruptTx = database.transaction('metadata', 'readwrite');
    const dwInterruptDone = transactionResult(dwInterruptTx);
    dwInterruptTx.objectStore('metadata').put({
      key: 'knowledge:generation-migration:snapshot-drift',
      value: { generationId: 'snapshot-drift', sourceRevision: 0, phase: 1, afterKey: null, copied: { records: 1, versions: 0, reviews: 0 } },
      updatedAt: new Date().toISOString(),
    });
    await dwInterruptDone;
    await lifecycle.createGeneration({ generationId: 'snapshot-drift', reason: 'legacy-v13-migration' });
    await putKnowledgeRecord({ id: 'legacy-bump', question: 'Tăng revision?', answer: 'Có.' }, { source: 'learned', bypassGenerationRouting: true });
    const recopied = await lifecycle.migrateLegacyKnowledgeSnapshot({ generationId: 'snapshot-drift', activate: false });
    assert.equal(recopied.state, 'ready');
    await lifecycle.deleteGeneration('snapshot-drift');

    // Scenario 9 (part B): Bootstrap auto-recovery falls back cleanly to healthy retained generation when active generation is corrupt
    // Corrupt active generation gen1Id by deleting its only record directly from knowledgeByGeneration
    const corruptTx = database.transaction(GENERATION_STORE_NAMES.records, 'readwrite');
    const corruptDone = transactionResult(corruptTx);
    corruptTx.objectStore(GENERATION_STORE_NAMES.records).delete([gen1Id, 'learned', 'initial-1']);
    await corruptDone;

    const fakeSearchClient = {
      search: async () => ({ result: null }),
      searchDetailed: async () => ({ result: null }),
      installEmbeddingModel: async () => undefined,
      removeEmbeddingModel: async () => undefined,
      installPack: async () => undefined,
      dispose: () => {},
    };
    const previousWindow = (globalThis as Record<string, unknown>).window;
    (globalThis as Record<string, unknown>).window = globalThis;
    try {
      await initializeDemi({
        knowledgeData: { qaData: [] },
        baseDataSignature: 'recovery-sig',
        searchClient: fakeSearchClient as any,
      });
    } finally {
      if (previousWindow === undefined) {
        delete (globalThis as Record<string, unknown>).window;
      } else {
        (globalThis as Record<string, unknown>).window = previousWindow;
      }
    }
    const recoveredCutover = await getGenerationCutoverConfig();
    assert.equal(recoveredCutover.mode, 'generation');
    assert.equal(recoveredCutover.activeGenerationId, restoredG2.generationId);

    await disableGenerationCutover();
  });
});

// Unused type/helper check references kept out of production runtime
void discardStagedKnowledgeRestore;
void LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY;
void LEGACY_KNOWLEDGE_WRITE_REVISION_KEY;

