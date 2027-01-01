import test, { after, afterEach, before, beforeEach, describe } from 'node:test';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildGenerationIndexRows, getGenerationRecordIndexKey, normalizeGenerationRecord, GENERATION_INDEX_STORES, GENERATION_ACTIVE_POINTER_KEY, pretrainedHnswIndexCache } from './infrastructure/knowledgeStore.ts';
import type { DemiHnswIndexHandle } from './bindings/demiWasm.ts';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { buildKnowledgePack, validatePackRecords } from './features/chat/chatRuntime.ts';
import demiKnowledgeData from './data/demi-knowledge.json' with {
  type: 'json',
};
import { calculateCharacterSimilarity, calculateLevenshtein, calculateSimilarity, extractCharacterNgrams, findBestAnswer, prepareComparableText, scorePreparedPair } from './engines/engines.ts';
import { findNearDuplicateKnowledge, learnFromCommand, parseLearnCommandPayload } from './engines/engines.ts';
import {
  buildLLMContext,
  buildMessageCitations,
  createChatController,
  createChatOrchestrator,
  createMessageId,
  evaluateAnswerTier,
  evaluateDirectAnswerCoverage,
  expandConversationalQuery,
  formatMessageTime,
  formatTier1DirectAnswer,
  getNextStreamIndex,
  HELP_COMMAND_MESSAGE,
  initializeDemi,
  LLM_LOCAL_FALLBACK_NOTE,
  parseSlashCommand,
  TIER1_DIRECT_THRESHOLD,
  TIER2_LLM_THRESHOLD,
  TIER3_INSUFFICIENT_DATA_MESSAGE,
  type ChatMessage,
} from './features/chat/chatRuntime.ts';
import { areQuestionsEquivalent, canonicalizeValue, computeQueryCoverage, computeTextDiff, createKnowledgeSignature, extractDocumentIdentifiers, extractKeywords, foldVietnameseText, getRecordCategory, getRecordDisplayQuestion, getSurrogateSafeSliceIndex, matchesRecordCategory, normalizeRecordKeywords, normalizeSearchText, normalizeText, installWasmTextNormalizer, sliceTextHeadSafe, stampVerifiedRecord, tokenizeDemfText, MAX_KNOWLEDGE_PACK_BYTES, MAX_KNOWLEDGE_PACK_RECORDS } from './utils/coreUtils.ts';
import { embedTextOffline, embedTextOfflineInto, cosineSimilarity, getOfflineVectorKeys, OFFLINE_EMBEDDING_DIMENSIONS } from './engines/engines.ts';
import { PRETRAINED_EMBEDDING_DIMENSIONS, cosineQuantizedEmbedding, pretrainedEmbeddingKeys, quantizePretrainedEmbedding } from './engines/engines.ts';
import { selectTopVectorKeys, tryNormalizeQueryVectorL2 } from './engines/engines.ts';
import {
  createOpfsRpcRequestEnvelope,
  createOpfsRpcResponseEnvelope,
  DEMF_MAGIC,
  DEMF_VERSION,
  FlatKnowledgeIndexBuffer,
} from './infrastructure/workers/knowledgeSearch.worker.ts';
import { buildAlternatingChatMessages, LLM_FALLBACK_SYSTEM_PROMPT, LLM_SYSTEM_PROMPT, normalizeConversationHistory } from './engines/engines.ts';
import {
  clearPretrainedEmbeddingIndex,
  countKnowledgeRecords,
  createKnowledgeReviewProposal,
  deleteKnowledgeDatabase,
  deleteKnowledgeRecord,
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
  resolveKnowledgeReviewProposal,
  rollbackActiveGeneration,
  searchKnowledgeCandidates,
  searchKnowledgeHybridCandidates,
  searchKnowledgeVectors,
  setKnowledgeMetadata,
  getAllCustomKnowledge,
  getCustomKnowledgeCount,
  getCustomKnowledgePage,
  getKnowledgeBrowserPage,
  replaceAllCustomKnowledge,
  createLearnedKnowledgeReviewProposal,
  getAllLearnedKnowledge,
  getLearnedKnowledgeCount,
  getLearnedKnowledgePage,
  getLearnedKnowledgeVersions,
  getPendingLearnedKnowledgeReviews,
  removeLearnedKnowledgeRecord,
  replaceAllLearnedKnowledge,
  resolveLearnedKnowledgeReview,
  saveLearnedKnowledgeRecord,
  openSqliteDatabaseWithOpfsLock,
} from './infrastructure/knowledgeStore.ts';
import { createFullBackup, LEARNED_KEY, parseFullBackup, CHAT_STORAGE_KEY, CUSTOM_KNOWLEDGE_BASE_KEY, CUSTOM_KNOWLEDGE_KEY, DEPRECATED_KNOWLEDGE_STORAGE_KEYS, LEARNING_SETTINGS_KEY, UNKNOWN_QUESTIONS_KEY, restoreFullBackup, clearChatHistory, clearUnknownQuestions, createKnowledgeExport, getKnowledgeOverrides, loadChatHistory, mergeKnowledgeEntries, parseKnowledgeFile, parseKnowledgeImport, purgeDeprecatedKnowledgeLocalStorage, saveChatHistory, recordUnknownQuestion, loadUnknownQuestions, createKnowledgeExportReport, createKnowledgeExportReportAsync, semanticDuplicate, resolveKnowledgeExportConflicts, createLearningSnapshot, restoreLearningSnapshot, loadLearningHistory, recordLearningHistory, deleteLearningHistoryEntry, clearLearningHistory, loadLearningSettings, saveLearningSettings, serializeJsonBlobAsync } from './utils/coreUtils.ts';
import { createKnowledgeController, createVerifiedKnowledgeExport, installKnowledgePack, parseKnowledgePackJsonl, prepareVerifiedExportReport, resolveVerifiedExportReport, sha256Hex, verifyKnowledgeExportResolution } from './features/chat/chatRuntime.ts';
import { commitStagedKnowledgeRestore, createKnowledgeBackupStream, stageKnowledgeRecordsRestore, stageKnowledgeRestore, exportFullBackup, getKnowledgeRestoreStatus, cleanupIncompleteKnowledgeRestores, restoreFullBackupData, restoreKnowledgeStreamToGeneration } from './infrastructure/knowledgeStore.ts';
import { createKnowledgeSearchClient } from './infrastructure/workers/workerClients.ts';
import { acquireLegacyKnowledgeWriteBarrier, GENERATION_CUTOVER_KEY, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, releaseLegacyKnowledgeWriteBarrier, renewLegacyKnowledgeWriteBarrier, initSqliteKnowledgeDb, onSqliteGenerationEvent, sqliteActiveGenerationId, sqliteSetMetadataValue, sqliteGetMetadataValue, sqliteStageRestoreBatch, sqliteCountStagedRestore, sqliteCreateBuildingGeneration, sqliteMarkGenerationReady, sqliteGetGenerationManifest, sqliteDeleteGenerationById, putKnowledgeRecordsSqlite, sqlitePutRecordsToGeneration, type SqliteDatabase } from './infrastructure/knowledgeStore.ts';

type StubSearchClient = Awaited<ReturnType<typeof createKnowledgeSearchClient>>;
type ReviewStateRecord = { conflicts: Array<Record<string, unknown>>; verifiedData?: unknown; [key: string]: unknown };
type TestStorageValue = { [index: number]: TestStorageValue; [key: string]: TestStorageValue };

test('holds the OPFS Web Lock through database close and delays release for Windows', async () => {
  let locked = false;
  let closed = false;
  const db: SqliteDatabase = {
    exec: () => undefined,
    prepare: () => {
      throw new Error('Unexpected statement in lock test.');
    },
    close: () => {
      closed = true;
    },
    isOpen: () => !closed,
  };
  const grantedLock = { name: 'demi-opfs-sqlite-lock', mode: 'exclusive' } as Lock;
  const grantingLockManager = {
    request: async (
      name: string,
      options: LockOptions,
      callback: (lock: Lock | null) => Promise<void>,
    ) => {
      assert.equal(name, 'demi-opfs-sqlite-lock');
      assert.equal(options.mode, 'exclusive');
      assert.equal(options.ifAvailable, true);
      locked = true;
      try {
        await callback(grantedLock);
      } finally {
        locked = false;
      }
    },
  } as Pick<LockManager, 'request'>;

  const opened = await openSqliteDatabaseWithOpfsLock(async () => db, grantingLockManager);
  assert.equal(opened, db);
  assert.equal(locked, true);
  opened?.close();
  await new Promise<void>((resolve) => setTimeout(resolve, 110));
  assert.equal(locked, false);
  assert.equal(closed, true);

  let openedWhileBusy = false;
  const busyLockManager = {
    request: async (
      name: string,
      options: LockOptions,
      callback: (lock: Lock | null) => Promise<void>,
    ) => {
      assert.equal(name, 'demi-opfs-sqlite-lock');
      assert.equal(options.mode, 'exclusive');
      assert.equal(options.ifAvailable, true);
      await callback(null);
    },
  } as Pick<LockManager, 'request'>;
  const busyResult = await openSqliteDatabaseWithOpfsLock(async () => {
    openedWhileBusy = true;
    return db;
  }, busyLockManager);
  assert.equal(busyResult, null);
  assert.equal(openedWhileBusy, false);

  let openedWithoutLockApi = false;
  const unsupportedLockResult = await openSqliteDatabaseWithOpfsLock(async () => {
    openedWithoutLockApi = true;
    return db;
  }, null);
  assert.equal(unsupportedLockResult, null);
  assert.equal(openedWithoutLockApi, false);
});

test('does not wait or open SQLite when another tab owns the OPFS lock', async () => {
  let openAttempted = false;
  const lockManager = {
    request: async (
      _name: string,
      options: LockOptions,
      callback: (lock: Lock | null) => Promise<void>,
    ) => {
      assert.equal(options.ifAvailable, true);
      await callback(null);
    },
  } as Pick<LockManager, 'request'>;

  const opened = await openSqliteDatabaseWithOpfsLock(async () => {
    openAttempted = true;
    throw new Error('The database must not open without the OPFS lock.');
  }, lockManager);

  assert.equal(opened, null);
  assert.equal(openAttempted, false);
});

test('routes OPFS follower worker RPC requests and stream responses through the leader channel', async () => {
  const worker = await readFile(
    new URL('./infrastructure/workers/knowledgeSearch.worker.ts', import.meta.url),
    'utf8',
  );
  const store = await readFile(
    new URL('./infrastructure/knowledgeStore.ts', import.meta.url),
    'utf8',
  );

  assert.match(worker, /new BroadcastChannel\(OPFS_RPC_CHANNEL_NAME\)/);
  assert.match(worker, /kind: 'rpc-request'/);
  assert.match(worker, /kind: 'rpc-response'/);
  assert.match(worker, /remoteRequestRoutes/);
  assert.match(worker, /remoteStreamRoutes/);
  assert.match(worker, /role === 'follower'[\s\S]*?sendRemoteRequest\(incoming\)/);
  assert.match(worker, /resetUnavailableSqliteKnowledgeDb/);
  assert.match(worker, /OPFS_LEADER_CHANGED/);
  assert.doesNotMatch(worker + store, /release-opfs|sqliteOpfsRelinquished/);
});

test('exchanges correlated follower RPC messages over BroadcastChannel', async () => {
  const channelName = `demi-opfs-rpc-test-${Date.now()}-${Math.random()}`;
  const leader = new BroadcastChannel(channelName);
  const follower = new BroadcastChannel(channelName);
  const isRecord = (value: unknown): value is Record<string, unknown> =>
    value !== null && typeof value === 'object' && !Array.isArray(value);

  const response = new Promise<Record<string, unknown>>((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('BroadcastChannel RPC timed out.')), 1_000);
    follower.onmessage = (event: MessageEvent<unknown>) => {
      if (!isRecord(event.data)) return;
      clearTimeout(timeout);
      resolve(event.data);
    };
    leader.onmessage = (event: MessageEvent<unknown>) => {
      if (!isRecord(event.data) || typeof event.data.from !== 'string' ||
        typeof event.data.rpcId !== 'number') return;
      leader.postMessage(createOpfsRpcResponseEnvelope(
        'leader',
        event.data.from,
        event.data.rpcId,
        { requestId: 12, result: { ready: true } },
      ));
    };
  });

  try {
    follower.postMessage(createOpfsRpcRequestEnvelope(
      'follower',
      1,
      { type: 'db-invoke', requestId: 12, fn: 'getKnowledgeRecords' },
    ));
    assert.deepEqual(await response, {
      kind: 'rpc-response',
      from: 'leader',
      to: 'follower',
      rpcId: 1,
      message: { requestId: 12, result: { ready: true } },
    });
  } finally {
    leader.close();
    follower.close();
  }
});

function createStubSearchClient() {
  return {
    search: async () => ({ result: null }),
    searchDetailed: async () => ({ result: null }),
    installEmbeddingModel: async () => undefined,
    removeEmbeddingModel: async () => undefined,
    installPack: async () => undefined,
    prepareExportReport: async () => ({ report: null, verifiedData: null }),
    resolveExportReport: async () => ({ report: null, verifiedData: null }),
    syncFlatIndex: async () => ({}),
    getFlatIndexStats: async () => ({}),
    compactFlatIndex: async () => ({}),
    dispose: () => {},
  };
}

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

async function withSqliteStatementFailure(
  match: (sql: string) => boolean,
  message: string,
  run: () => Promise<void>,
) {
  const db = await initSqliteKnowledgeDb();
  if (!db) return run();
  const originalPrepare = db.prepare.bind(db);
  db.prepare = (sql: string) => {
    if (match(sql)) throw new Error(message);
    return originalPrepare(sql);
  };
  try {
    await run();
  } finally {
    db.prepare = originalPrepare;
  }
}

function sqliteRows(
  db: SqliteDatabase,
  sql: string,
  bindings: Array<string | number | null> = [],
): Array<Record<string, unknown>> {
  const statement = db.prepare(sql);
  try {
    if (bindings.length) statement.bind(bindings);
    const rows: Array<Record<string, unknown>> = [];
    while (statement.step()) {
      const row = statement.get({});
      if (row) rows.push(row);
    }
    return rows;
  } finally {
    statement.finalize();
  }
}

async function withStagingQuotaFailure(run: () => Promise<void>) {
  return withSqliteStatementFailure(
    (sql) => /INSERT INTO restore_staging/i.test(sql),
    'Simulated storage quota exceeded (QuotaExceededError)',
    run,
  );
}

async function withAbortOnKnowledgePut(run: () => Promise<void>) {
  return withSqliteStatementFailure(
    (sql) => /INTO knowledge_records/i.test(sql) && /INSERT/i.test(sql),
    'Simulated knowledge write failure',
    run,
  );
}


async function withGlobalWindow(
  run: () => Promise<void>,
  {
    windowValue = globalThis,
    localStorage,
  }: {
    windowValue?: unknown;
    localStorage?: Storage;
  } = {},
) {
  const globalObj = globalThis as Record<string, unknown>;
  const previousWindow = globalObj.window;
  const previousLocalStorage = globalObj.localStorage;
  globalObj.window = windowValue;
  if (localStorage !== undefined) {
    globalObj.localStorage = localStorage;
  }
  try {
    await run();
  } finally {
    if (previousWindow === undefined) {
      delete globalObj.window;
    } else {
      globalObj.window = previousWindow;
    }
    if (localStorage !== undefined) {
      if (previousLocalStorage === undefined) {
        delete globalObj.localStorage;
      } else {
        globalObj.localStorage = previousLocalStorage;
      }
    }
  }
}

async function withAbortOnRecordDelete(
  source: string,
  abortOnCall: number,
  run: () => Promise<void>,
) {
  // [SQLITE] Inject the mid-transaction abort at the SQLite statement layer:
  // the Nth record delete for `source` performs its step and then throws so
  // the surrounding BEGIN IMMEDIATE transaction rolls back.
  const db = await initSqliteKnowledgeDb();
  if (!db) return run();
  const originalPrepare = db.prepare.bind(db);
  let matchCount = 0;
  db.prepare = (sql: string) => {
    const statement = originalPrepare(sql);
    if (!/^DELETE FROM knowledge_records WHERE generationId = \? AND source = \? AND id = \?$/.test(sql.trim())) {
      return statement;
    }
    type Statement = ReturnType<SqliteDatabase['prepare']>;
    let boundValues: unknown[] = [];
    let counted = false;
    const wrapped: Statement = {
      bind(values) {
        boundValues = [...values];
        statement.bind(values);
        return wrapped;
      },
      step() {
        if (!counted && boundValues[1] === source) {
          counted = true;
          matchCount += 1;
          if (matchCount === abortOnCall) {
            statement.step();
            throw new Error('Simulated knowledge record delete abort.');
          }
        }
        return statement.step();
      },
      get(target) {
        return statement.get(target);
      },
      reset() {
        statement.reset();
      },
      finalize() {
        statement.finalize();
      },
    };
    return wrapped;
  };
  try {
    await run();
  } finally {
    db.prepare = originalPrepare;
  }
}

type KnowledgeControllerOptions = Parameters<typeof createKnowledgeController>[0];

function createTestKnowledgeController(
  overrides: Partial<KnowledgeControllerOptions> & Pick<KnowledgeControllerOptions, 'knowledgeData'>,
) {
  return createKnowledgeController({
    searchClientRef: { current: null },
    indexReadyRef: { current: false },
    setIsDataLoading: () => {},
    setExportReview: () => {},
    setShowLearningManager: () => {},
    appendBotReply: () => {},
    refreshLearnedKnowledge: async () => {},
    ...overrides,
  });
}

async function resetDeviceKnowledgeStores({
  baseQaData = [],
  baseSignature: _baseSignature = 'test-sig',
  customRecords = [],
  learnedRecords = [],
}: {
  baseQaData?: Record<string, unknown>[];
  baseSignature?: string;
  customRecords?: Record<string, unknown>[];
  learnedRecords?: Record<string, unknown>[];
}) {
  await deleteKnowledgeDatabase();
  await replaceKnowledgeSource('bundled', baseQaData);
  await replaceAllCustomKnowledge(customRecords);
  await replaceAllLearnedKnowledge(learnedRecords);
}

async function withMockExportDownload(
  run: (ctx: { getLastJson: () => string; clearLastJson: () => void }) => Promise<void>,
) {
  const previousWindow = (globalThis as Record<string, unknown>).window;
  const previousDocument = (globalThis as Record<string, unknown>).document;
  const originalBlob = globalThis.Blob;
  const originalCreateObjectURL = globalThis.URL.createObjectURL;
  const originalRevokeObjectURL = globalThis.URL.revokeObjectURL;
  const localStorage = new MemoryStorage();
  let lastJson = '';
  let downloadSeq = 0;

  (globalThis as Record<string, unknown>).window = {
    confirm: () => true,
    setTimeout: () => 0,
    localStorage,
  };
  (globalThis as Record<string, unknown>).document = {
    createElement: () => ({ href: '', download: '', click: () => {}, remove: () => {} }),
    body: { appendChild: () => {} },
  };
  globalThis.URL.createObjectURL = ((blob: { __text?: string }) => {
    lastJson = blob?.__text ?? '';
    downloadSeq += 1;
    return `blob:test-${downloadSeq}`;
  }) as typeof URL.createObjectURL;
  globalThis.URL.revokeObjectURL = (() => {}) as typeof URL.revokeObjectURL;
  globalThis.Blob = class MockBlob {
    __text: string;
    constructor(parts: BlobPart[]) {
      this.__text = parts.map((part) => String(part)).join('');
    }
    text() {
      return Promise.resolve(this.__text);
    }
  } as unknown as typeof Blob;

  try {
    await run({
      getLastJson: () => lastJson,
      clearLastJson: () => {
        lastJson = '';
      },
    });
  } finally {
    globalThis.Blob = originalBlob;
    globalThis.URL.createObjectURL = originalCreateObjectURL;
    globalThis.URL.revokeObjectURL = originalRevokeObjectURL;
    if (previousWindow === undefined) {
      delete (globalThis as Record<string, unknown>).window;
    } else {
      (globalThis as Record<string, unknown>).window = previousWindow;
    }
    if (previousDocument === undefined) {
      delete (globalThis as Record<string, unknown>).document;
    } else {
      (globalThis as Record<string, unknown>).document = previousDocument;
    }
  }
}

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
      searchClient: createStubSearchClient(),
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
      searchClient: createStubSearchClient(),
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

test('initializeDemi skips redundant bundled writes when bundled-signature matches and updates when it changes', async () => {
  await deleteKnowledgeDatabase();
  await withGlobalWindow(async () => {
    try {
      await initializeDemi({
        knowledgeData: {
          qaData: [{ id: 'bundled-sig-a', keywords: ['alpha'], answer: 'Alpha answer.' }],
        },
        baseDataSignature: 'sig-v1',
        searchClient: createStubSearchClient() as unknown as StubSearchClient,
      });

      assert.equal(await getKnowledgeMetadata('bundled-signature'), 'sig-v1');
      const firstPass = await getKnowledgeRecordsByIds(['bundled-sig-a'], { source: 'bundled' });
      assert.equal(firstPass.length, 1);

      // Same signature skips replaceKnowledgeSource('bundled', ...)
      await initializeDemi({
        knowledgeData: {
          qaData: [{ id: 'bundled-sig-b', keywords: ['beta'], answer: 'Beta answer.' }],
        },
        baseDataSignature: 'sig-v1',
        searchClient: createStubSearchClient() as unknown as StubSearchClient,
      });
      const skippedPassA = await getKnowledgeRecordsByIds(['bundled-sig-a'], { source: 'bundled' });
      const skippedPassB = await getKnowledgeRecordsByIds(['bundled-sig-b'], { source: 'bundled' });
      assert.equal(skippedPassA.length, 1);
      assert.equal(skippedPassB.length, 0);

      // Changed signature re-syncs bundled source and updates bundled-signature metadata
      await initializeDemi({
        knowledgeData: {
          qaData: [{ id: 'bundled-sig-b', keywords: ['beta'], answer: 'Beta answer.' }],
        },
        baseDataSignature: 'sig-v2',
        searchClient: createStubSearchClient() as unknown as StubSearchClient,
      });
      assert.equal(await getKnowledgeMetadata('bundled-signature'), 'sig-v2');
      const updatedPassA = await getKnowledgeRecordsByIds(['bundled-sig-a'], { source: 'bundled' });
      const updatedPassB = await getKnowledgeRecordsByIds(['bundled-sig-b'], { source: 'bundled' });
      assert.equal(updatedPassA.length, 0);
      assert.equal(updatedPassB.length, 1);
    } finally {
      await deleteKnowledgeDatabase();
    }
  });
});

test('initializeDemi propagates TimeoutError from optional embedding-metadata step', async () => {
  await deleteKnowledgeDatabase();
  // [SQLITE] SQLite reads are synchronous, so the runStep timer can never
  // fire mid-query the way a stalled storage request did. Instead inject a
  // TimeoutError-named failure into the metadata SELECT, armed by the
  // onProgress callback right after the preceding 'local-state' step so only
  // the embedding-metadata read is affected.
  const db = await initSqliteKnowledgeDb();
  assert.ok(db, 'SQLite knowledge store must initialize for this test');
  let failMetadataRead = false;
  const originalPrepare = db.prepare.bind(db);
  db.prepare = (sql: string) => {
    if (failMetadataRead && /FROM metadata WHERE key/i.test(sql)) {
      const error = new Error('Simulated stalled metadata read');
      error.name = 'TimeoutError';
      throw error;
    }
    return originalPrepare(sql);
  };

  await withGlobalWindow(async () => {
    try {
      await assert.rejects(
        initializeDemi({
          knowledgeData: { qaData: [] },
          baseDataSignature: 'timeout-sig',
          searchClient: createStubSearchClient() as unknown as StubSearchClient,
          timeoutMs: 15,
          onProgress: (progress) => {
            if (progress.name === 'local-state' && progress.status === 'complete') {
              failMetadataRead = true;
            }
          },
        }),
        (error: Error) => error.name === 'TimeoutError',
      );
    } finally {
      db.prepare = originalPrepare;
      await deleteKnowledgeDatabase();
    }
  });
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
  const cases: Array<{ input: unknown; normalized: string; searchNormalized: string }> = [
    { input: '  E\u0301COLE   中 文  ', normalized: 'école 中 文', searchNormalized: 'ecole 中 文' },
    { input: 'العَرَبِيَّة', normalized: 'العَرَبِيَّة', searchNormalized: 'العَرَبِيَّة' },
    { input: '  Câu hỏi ĐẶC BIỆT  ', normalized: 'câu hỏi đặc biệt', searchNormalized: 'cau hoi đac biet' },
    { input: null, normalized: '', searchNormalized: '' },
  ];
  for (const { input, normalized, searchNormalized } of cases) {
    assert.equal(normalizeText(input), normalized);
    assert.equal(normalizeSearchText(input), searchNormalized);
  }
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
  assert.equal(duplicate.duplicate!.answer, 'A unit of text.');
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

test('text normalization falls back safely when installed WASM methods throw or return invalid values', () => {
  const originalWarn = console.warn;
  console.warn = () => {};
  installWasmTextNormalizer({
    normalizeText: () => { throw new Error('simulated WASM failure'); },
    normalizeSearchText: () => null as unknown as string,
  });
  try {
    assert.equal(normalizeText('Xin chào!'), 'xin chào');
    assert.equal(normalizeSearchText('Đặng'), 'đang');
  } finally {
    installWasmTextNormalizer(null);
    console.warn = originalWarn;
  }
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

test('offline embedding validates input and cosine similarity handles non-unit vectors', () => {
  assert.throws(() => embedTextOffline(123), /phải là chuỗi/);
  assert.throws(() => embedTextOffline('test', 8), /Số chiều/);
  assert.throws(() => cosineSimilarity(new Float32Array(2), new Float32Array(3)), /cùng số chiều/);
  assert.throws(() => cosineSimilarity(new Float32Array(0), new Float32Array(0)), /không được rỗng/);
  assert.throws(() => cosineSimilarity(Float32Array.of(Number.NaN), Float32Array.of(1)), /không hữu hạn/);
  assert.ok(Math.abs(
    cosineSimilarity(Float32Array.of(2, 0), Float32Array.of(10, 10)) - Math.SQRT1_2
  ) < 1e-6);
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

test('restores full backup data, review proposals, and version history into the SQLite generation store and purges deprecated mirrors', async () => {
  const storage = new MemoryStorage();
  const oldRecord = {
    id: 'old-entry',
    question: 'Old knowledge?',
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
  storage.setItem(LEARNED_KEY, JSON.stringify([oldRecord]));
  storage.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify([{ id: 'stale-custom', keywords: ['stale'], answer: 'Stale.' }]));
  storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, 'stale-base-signature');
  saveLearningSettings({ learningCount: 4 }, storage);
  const backup = parseFullBackup(JSON.stringify(createFullBackup(
    bundledKnowledge,
    storage,
    {
      [LEARNED_KEY]: [replacement],
      [LEARNING_SETTINGS_KEY]: { learningCount: 15 },
    },
    history,
  )));

  const result = await restoreFullBackupData(
    backup,
    bundledKnowledge,
    { storage },
  );

  assert.equal(result.committed, true);
  assert.equal((await searchKnowledgeCandidates('Restored knowledge?'))
    .some((record) => record.id === replacement.id), true);
  assert.equal((await searchKnowledgeCandidates('Old knowledge?'))
    .some((record) => record.id === oldRecord.id), false);
  assert.deepEqual((await getAllLearnedKnowledge()).map((r) => r.id), [replacement.id]);
  assert.equal((await getKnowledgeVersions(oldRecord.id, { source: 'learned' })).length, 1);
  assert.equal((await getKnowledgeReviewProposals({ status: 'pending_review' })).length, 1);
  assert.equal(storage.getItem(LEARNED_KEY), null);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), null);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), null);
  assert.deepEqual(loadLearningSettings(storage), { learningCount: 15 });
});

test('restores a v1 backup file into the SQLite generation store without retaining localStorage mirrors', async () => {
  const storage = new MemoryStorage();
  const v1Record = {
    id: 'v1-backup-record',
    question: 'V1 backup question?',
    answer: 'Recovered from a v1 JSON backup.',
    keywords: ['v1'],
  };
  const { knowledgeHistory: _history, ...v1Payload } = createFullBackup(
    bundledKnowledge,
    storage,
    { [LEARNED_KEY]: [v1Record] },
  );
  const backup = parseFullBackup(JSON.stringify({
    ...v1Payload,
    schemaVersion: 1,
  }));

  await restoreFullBackupData(backup, bundledKnowledge, { storage });

  assert.equal((await searchKnowledgeCandidates('V1 backup question?'))
    .some((record) => record.id === v1Record.id), true);
  assert.deepEqual((await getAllLearnedKnowledge()).map((r) => r.id), [v1Record.id]);
  assert.equal(storage.getItem(LEARNED_KEY), null);
});

test('rolls back localStorage and preserves active SQLite generation on commit failure', async () => {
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
  saveLearningSettings({ learningCount: 9 }, storage);
  const backup = makeBackup(storage, [backupRecord]);
  await withAbortOnKnowledgePut(async () => {
    await assert.rejects(restoreFullBackupData(
      backup,
      bundledKnowledge,
      { storage },
    ));
  });

  assert.equal((await searchKnowledgeCandidates('Current knowledge?'))
    .some((record) => record.id === currentRecord.id), true);
  assert.equal((await searchKnowledgeCandidates('Backup knowledge?'))
    .some((record) => record.id === backupRecord.id), false);
  assert.deepEqual(loadLearningSettings(storage), { learningCount: 9 });
});

test('rolls back active SQLite generation and localStorage when localStorage write fails after Generation commit', async () => {
  const backing = new MemoryStorage();
  const currentRecord = {
    id: 'compensation-current',
    question: 'Compensation current?',
    answer: 'Must remain active after localStorage failure.',
  };
  const backupRecord = {
    id: 'compensation-incoming',
    question: 'Compensation incoming?',
    answer: 'Must be rolled back.',
    keywords: ['compensation'],
    status: 'approved',
  };
  await putKnowledgeRecords([currentRecord], { source: 'learned' });
  saveLearningSettings({ learningCount: 3 }, backing);
  const backup = parseFullBackup(JSON.stringify(createFullBackup(
    bundledKnowledge,
    backing,
    {
      [LEARNED_KEY]: [backupRecord],
      [LEARNING_SETTINGS_KEY]: { learningCount: 88 },
    },
    { versions: [], reviews: [] },
  )));

  let failSettingsWrite = true;
  const failingStorage: Storage = {
    get length() { return backing.length; },
    clear: () => backing.clear(),
    key: (index: number) => backing.key(index),
    getItem: (key: string) => backing.getItem(key),
    removeItem: (key: string) => backing.removeItem(key),
    setItem: (key: string, value: string) => {
      if (key === LEARNING_SETTINGS_KEY && failSettingsWrite) {
        failSettingsWrite = false;
        throw new Error('Simulated localStorage quota error');
      }
      backing.setItem(key, value);
    },
  };

  await assert.rejects(
    restoreFullBackupData(backup, bundledKnowledge, { storage: failingStorage }),
    /Không thể ghi dữ liệu hội thoại\/cài đặt vào localStorage/i,
  );

  assert.equal((await searchKnowledgeCandidates('Compensation current?'))
    .some((record) => record.id === currentRecord.id), true);
  assert.equal((await searchKnowledgeCandidates('Compensation incoming?'))
    .some((record) => record.id === backupRecord.id), false);
  assert.deepEqual(loadLearningSettings(backing), { learningCount: 3 });
});

test('keeps active Generation and active localStorage unchanged when staging hits a SQLite quota error', async () => {
  const storage = new MemoryStorage();
  const currentRecord = {
    id: 'current-quota-record',
    question: 'Current quota question?',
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
  saveLearningSettings({ learningCount: 6 }, storage);
  const backup = makeBackup(storage, [incomingRecord]);
  await withStagingQuotaFailure(async () => {
    await assert.rejects(restoreFullBackupData(
      backup,
      bundledKnowledge,
      { storage },
    ), /quota|Quota/i);
  });

  assert.equal((await searchKnowledgeCandidates('Current quota question?'))
    .some((record) => record.id === currentRecord.id), true);
  assert.deepEqual(loadLearningSettings(storage), { learningCount: 6 });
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
    }) as unknown as StubSearchClient,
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
    }) as unknown as StubSearchClient,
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

test('uses the LLM strictly for Tier 2 (0.55 <= S < 0.85) or coverage-demoted entries and blocks Tier 3 hallucination', () => {
  const orchestrator = createChatOrchestrator({
    getSearchClient: () => null,
    isIndexReady: () => false,
    getBundledKnowledge: () => [],
  });

  // Tầng 3 (S < 0.55 / unknown): MUST NOT call LLM even when loaded
  assert.equal(orchestrator.shouldUseLLM({ status: 'unknown', answer: '', question: '', score: 0.2 }, 'loaded'), false);
  assert.equal(orchestrator.shouldUseLLM({ status: 'unknown', answer: '', question: '' }, 'not-loaded'), false);
  assert.equal(orchestrator.shouldUseLLM({
    status: 'ambiguous',
    answer: 'Gần khớp',
    question: 'abc',
    score: 0.54,
    entry: { question: 'abc', answer: 'Gần khớp', source: 'bundled' },
  }, 'loaded', 'abc'), false);

  // Tầng 2 (0.55 <= S < 0.85): MUST use LLM when loaded, NEVER when not-loaded
  assert.equal(orchestrator.shouldUseLLM({
    status: 'ambiguous',
    answer: 'Trung bình',
    question: 'Luật giao thông',
    score: 0.68,
    entry: { question: 'Luật giao thông', answer: 'Trung bình', source: 'bundled' },
  }, 'loaded', 'Luật giao thông'), true);
  assert.equal(orchestrator.shouldUseLLM({
    status: 'matched',
    answer: 'Đáp án mẫu',
    question: 'Đáp án mẫu',
    score: 0.8,
    entry: { question: 'Đáp án mẫu', answer: 'Đáp án mẫu', category: 'general', source: 'bundled' },
  }, 'loaded', 'Đáp án mẫu'), true);
  assert.equal(orchestrator.shouldUseLLM({
    status: 'ambiguous',
    answer: 'Trung bình',
    question: 'Luật giao thông',
    score: 0.68,
    entry: { question: 'Luật giao thông', answer: 'Trung bình', source: 'bundled' },
  }, 'not-loaded', 'Luật giao thông'), false);

  // Tầng 1 (S >= 0.85 with valid source and full coverage): MUST answer directly without LLM
  assert.equal(orchestrator.shouldUseLLM({
    status: 'matched',
    answer: 'Đáp án chính xác',
    question: 'DEMF v2 là gì?',
    score: 0.92,
    questionCoverage: 1,
    entry: { question: 'DEMF v2 là gì?', answer: 'Đáp án chính xác', source: 'learned' },
  }, 'loaded', 'DEMF v2 là gì?'), false);
});

test('createChatController executes /clear without ghost user messages and guards unknown commands', () => {
  const replies: string[] = [];
  let messages: ChatMessage[] = [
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
    llmState: { status: 'not-loaded', progress: null, error: '', modelId: '', device: null, dtype: null, cached: null },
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

test('uses the 100,000-record and 128 MiB import limits', async () => {
  assert.equal(MAX_KNOWLEDGE_PACK_RECORDS, 100_000);
  assert.equal(MAX_KNOWLEDGE_PACK_BYTES, 128 * 1024 * 1024);
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: 'a'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };

  assert.throws(
    () => validatePackRecords(new Array<never>(MAX_KNOWLEDGE_PACK_RECORDS + 1), manifest.packId),
    /100000/,
  );
  assert.throws(
    () => parseKnowledgePackJsonl('', {
      ...manifest,
      recordCount: MAX_KNOWLEDGE_PACK_RECORDS + 1,
    }),
    /100000/,
  );
  await assert.rejects(
    installKnowledgePack({
      manifest,
      file: {
        size: MAX_KNOWLEDGE_PACK_BYTES + 1,
        arrayBuffer: async () => {
          throw new Error('Oversized pack should be rejected before reading.');
        },
      },
    }),
    /128 MiB/,
  );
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

test('verifies checksum and installs a knowledge pack into the SQLite store', async () => {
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

test('restores more than one store page atomically with bounded staging reads', async () => {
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
  sqliteSetMetadataValue(database, 'restore:restore-other-session', {
    restoreId: 'restore-other-session',
    state: 'staged',
    records: 1,
  });
  sqliteStageRestoreBatch(database, 'restore-other-session', [{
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
  }]);

  await commitStagedKnowledgeRestore(staged.restoreId);

  assert.equal(sqliteCountStagedRestore(database, 'restore-other-session'), 1,
    'A separate restore session must remain staged');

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
  database.exec('DELETE FROM knowledge_versions; DELETE FROM knowledge_reviews;');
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
  // [SQLITE] Fixtures live in the SQLite metadata + restore_staging tables,
  // mirroring the journals the streaming restore writes.
  const sqliteDb = await initSqliteKnowledgeDb();
  assert.ok(sqliteDb);
  sqliteSetMetadataValue(sqliteDb, 'restore:restore-abandoned', {
    restoreId: 'restore-abandoned',
    state: 'receiving',
    startedAt: new Date(Date.now() - 48 * 60 * 60 * 1000).toISOString(),
  });
  sqliteStageRestoreBatch(sqliteDb, 'restore-abandoned', [
    { source: 'learned', id: 'orphan', index: 0, record: { id: 'orphan' } },
  ]);
  sqliteSetMetadataValue(sqliteDb, 'restore:cleanup:restore-committed', {
    restoreId: 'restore-committed',
    state: 'cleanup',
    completedAt: new Date().toISOString(),
  });
  sqliteStageRestoreBatch(sqliteDb, 'restore-committed', [
    { source: 'learned', id: 'committed-orphan', index: 0, record: { id: 'committed-orphan' } },
  ]);

  assert.equal(await cleanupIncompleteKnowledgeRestores(), 2);
  assert.equal(sqliteGetMetadataValue(sqliteDb, 'restore:restore-abandoned'), undefined);
  assert.equal(sqliteCountStagedRestore(sqliteDb, 'restore-abandoned'), 0);
  assert.equal(sqliteGetMetadataValue(sqliteDb, 'restore:cleanup:restore-committed'), undefined);
  assert.equal(sqliteCountStagedRestore(sqliteDb, 'restore-committed'), 0);
});

test('keeps the active database unchanged when staging hits a quota error', async () => {
  await putKnowledgeRecords([
    { id: 'live', question: 'Dữ liệu đang hoạt động', answer: 'Phải được giữ nguyên.' },
  ], { source: 'learned' });
  const backup = await backupText();
  await withStagingQuotaFailure(async () => {
    await assert.rejects(
      stageKnowledgeRestore(new Blob([backup])),
      /quota|Quota/i
    );
  });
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

  await withAbortOnKnowledgePut(async () => {
    await assert.rejects(commitStagedKnowledgeRestore(staged.restoreId));
  });
  assert.equal(await countKnowledgeRecords(), 2);
  assert.equal((await searchKnowledgeCandidates('Bản ghi phát sinh')).some((item) => item.id === 'new-live'), true);
});
});

describe("knowledgeDatabase.test.ts", () => {
beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('initializes Generation mode on a fresh SQLite store with no legacy data', async () => {
  await openKnowledgeDatabase();
  const cutoverStatus = await getGenerationCutoverStatus({ verifyChecksum: true });
  assert.equal(cutoverStatus.cutover.mode, 'generation');
  assert.equal(cutoverStatus.pointer?.generationId, 'gen-initial');
  assert.equal(cutoverStatus.activeHealth?.ok, true);
  assert.equal(await countKnowledgeRecords(), 0);
  assert.equal((await searchKnowledgeCandidates('Kiến thức từ store cũ')).length, 0);
});

test('Generation mutation APIs respect durable write barrier lease, renewal, and release', async () => {
  const database = await openKnowledgeDatabase();
  const barrier = await acquireLegacyKnowledgeWriteBarrier(database);
  try {
    await assert.rejects(
      acquireLegacyKnowledgeWriteBarrier(database),
      /already holds the write barrier/i,
    );
    assert.equal(await renewLegacyKnowledgeWriteBarrier(database, barrier), true);
    await assert.rejects(
      putKnowledgeRecord({
        id: 'blocked-by-barrier',
        question: 'Không được ghi khi write barrier đang giữ lease',
        answer: 'Ghi phải bị chặn.',
      }, { source: 'learned' }),
      /writes are paused/i,
    );
  } finally {
    await releaseLegacyKnowledgeWriteBarrier(database, barrier);
  }

  await putKnowledgeRecord({
    id: 'post-barrier-write',
    question: 'Ghi Generation sau khi mở khóa barrier',
    answer: 'Phải ghi và tra cứu thành công.',
  }, { source: 'learned' });
  const results = await searchKnowledgeCandidates('Ghi Generation sau khi mở khóa barrier');
  assert.equal(results.some((record) => record.id === 'post-barrier-write'), true);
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
    setKnowledgeMetadata(GENERATION_CUTOVER_KEY, null),
    /reserved for database lifecycle management/i,
  );
  await assert.rejects(
    setKnowledgeMetadata(GENERATION_ACTIVE_POINTER_KEY, null),
    /reserved for database lifecycle management/i,
  );
  assert.equal(await getKnowledgeMetadata(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY), undefined);
  const cutoverEntry = await getKnowledgeMetadata(GENERATION_CUTOVER_KEY) as { mode?: string } | undefined;
  assert.equal(cutoverEntry?.mode, 'generation');
  const cutoverConfig = await getGenerationCutoverConfig(database);
  assert.equal(cutoverConfig.mode, 'generation');
  assert.equal(cutoverConfig.activeGenerationId, 'gen-initial');
});

test('write barrier blocks every guarded Generation writer entry point', async () => {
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
      await assert.rejects(writer(), /writes are paused/i, `${name} bypassed the write barrier.`);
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

  // [SQLITE] Token postings live in knowledge_token_lookup keyed by
  // (generationId, value, source, recordId).
  const sqliteDb = await initSqliteKnowledgeDb();
  assert.ok(sqliteDb);
  const activeGenerationId = sqliteActiveGenerationId(sqliteDb);
  assert.ok(activeGenerationId);
  const posting = sqliteRows(
    sqliteDb,
    'SELECT value, recordId FROM knowledge_token_lookup WHERE generationId = ? AND value = ? AND source = ? AND recordId = ?',
    [activeGenerationId, 'dùng', 'learned', 'source-token-record'],
  )[0];
  assert.equal(posting?.value, 'dùng');
  assert.equal(posting?.recordId, 'source-token-record');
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

  // [SQLITE] Inject the pretrained embedding directly into the SQLite record
  // row (JSON payload + dedicated embedding column), mirroring the tagged
  // Int8Array serialization used by the storage layer.
  const sqliteDb = await initSqliteKnowledgeDb();
  assert.ok(sqliteDb);
  const activeGenerationId = sqliteActiveGenerationId(sqliteDb);
  assert.ok(activeGenerationId);
  const storedRows = sqliteRows(
    sqliteDb,
    'SELECT record FROM knowledge_records WHERE generationId = ? AND source = ? AND id = ?',
    [activeGenerationId, 'learned', 'pretrained-remove'],
  );
  assert.equal(storedRows.length, 1);
  const storedRecord = JSON.parse(String(storedRows[0].record)) as Record<string, unknown>;
  storedRecord.pretrainedEmbedding = { __demiInt8Array__: 'AQID' };
  storedRecord.pretrainedVectorKeys = ['1:+', '2:+'];
  storedRecord.pretrainedEmbeddingVersion = 1;
  const updateEmbedding = sqliteDb.prepare(
    'UPDATE knowledge_records SET record = ?, pretrained_embedding = ? WHERE generationId = ? AND source = ? AND id = ?'
  );
  updateEmbedding.bind([
    JSON.stringify(storedRecord),
    new Int8Array([1, 2, 3]),
    activeGenerationId,
    'learned',
    'pretrained-remove',
  ]);
  updateEmbedding.step();
  updateEmbedding.finalize();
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
  assert.ok(merged);
  assert.equal(merged.answer, latest.answer);
  assert.equal(merged.notes, latest.notes);
  assert.equal(merged.pretrainedEmbeddingVersion, 1);
  assert.deepEqual([...(merged.pretrainedEmbedding as number[])], [1, 2, 3]);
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
  assert.ok(second.records.every((record) => record.id > first.nextCursor!));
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

test('rejects invalid records before writing data', async () => {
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
    getKnowledgePage({ source: 'learned', afterId: '' }),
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

test('stores custom knowledge directly in the SQLite generation store and purges deprecated localStorage mirrors cleanly', async () => {
  await replaceAllCustomKnowledge([
    { id: 'custom-a', keywords: ['câu hỏi A'], answer: 'Trả lời A' },
    { id: 'custom-b', keywords: ['câu hỏi B'], answer: 'Trả lời B' },
  ]);

  const records = await getAllCustomKnowledge();
  assert.deepEqual(records.map((record) => record.id), ['custom-a', 'custom-b']);
  assert.equal(records[0].answer, 'Trả lời A');

  const storage = new MemoryStorage();
  for (const deprecatedKey of DEPRECATED_KNOWLEDGE_STORAGE_KEYS) {
    storage.setItem(deprecatedKey, 'deprecated-data');
  }
  storage.setItem(CHAT_STORAGE_KEY, JSON.stringify([{ id: 'm1', sender: 'user', text: 'Xin chào', time: '09:00' }]));
  storage.setItem(LEARNING_SETTINGS_KEY, JSON.stringify({ learningCount: 3 }));

  assert.equal(purgeDeprecatedKnowledgeLocalStorage(storage), DEPRECATED_KNOWLEDGE_STORAGE_KEYS.length);
  for (const deprecatedKey of DEPRECATED_KNOWLEDGE_STORAGE_KEYS) {
    assert.equal(storage.getItem(deprecatedKey), null);
  }
  assert.equal(loadChatHistory(storage).length, 1);
  assert.deepEqual(loadLearningSettings(storage), { learningCount: 3 });
});

test('supports paginated reads and replacing custom knowledge', async () => {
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

test('initializeDemi purges deprecated localStorage keys without importing them into the SQLite generation store', async () => {
  const storage = new MemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify([{ id: 'legacy-c', keywords: ['old'], answer: 'Old' }]));
  storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, 'legacy-sig');
  storage.setItem(LEARNED_KEY, JSON.stringify([{ id: 'legacy-l', question: 'Old?', answer: 'Old.' }]));
  saveChatHistory([{ id: 'keep-chat', sender: 'user', text: 'Giữ lại', time: '10:00' }], storage);

  await withGlobalWindow(async () => {
    const result = await initializeDemi({
      knowledgeData: {
        qaData: [{ id: 'bundled-init-1', keywords: ['khởi tạo'], answer: 'Nội dung khởi tạo.' }],
      },
      baseDataSignature: 'init-sig',
      searchClient: createStubSearchClient() as unknown as StubSearchClient,
    });
    assert.equal(result.learnedTotal, 0);
    assert.deepEqual(result.learnedRecords, []);
    assert.equal(await getLearnedKnowledgeCount(), 0);
    assert.equal(await getCustomKnowledgeCount(), 0);
    assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), null);
    assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), null);
    assert.equal(storage.getItem(LEARNED_KEY), null);
    assert.equal(loadChatHistory(storage).length, 1);
  }, { localStorage: storage });
});

test('replaceAllLearnedKnowledge rejects duplicate IDs atomically without corrupting active records', async () => {
  await saveLearnedKnowledgeRecord({
    id: 'keep-learned',
    question: 'Bản ghi đang có',
    answer: 'Phải được giữ nguyên khi thay thế lỗi.',
  });

  await assert.rejects(
    replaceAllLearnedKnowledge([
      { id: 'duplicate', question: 'Câu hỏi A', answer: 'Trả lời A' },
      { id: 'duplicate', question: 'Câu hỏi B', answer: 'Trả lời B' },
    ]),
    /ID bị trùng/,
  );

  assert.equal(await getLearnedKnowledgeCount(), 1);
  assert.equal((await getAllLearnedKnowledge())[0].id, 'keep-learned');
});

test('supports incremental CRUD without rewriting the full learned source', async () => {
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
  assert.equal(timeoutWorker.messages.at(-1)?.type, 'terminate');
  await new Promise<void>((resolve) => setTimeout(resolve, 170));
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
  assert.equal(worker.messages.at(-1)?.type, 'terminate');
  await new Promise<void>((resolve) => setTimeout(resolve, 170));
  assert.equal(worker.terminated, true);
});
});

describe("chatStorage.test.ts", () => {

test('saveChatHistory and loadChatHistory persist messages and reset isStreaming', () => {
  const storage = new MemoryStorage();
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
  const storage = new MemoryStorage();
  storage.setItem(CHAT_STORAGE_KEY, '{broken-json');
  assert.deepEqual(loadChatHistory(storage), []);

  storage.setItem(CHAT_STORAGE_KEY, JSON.stringify({ invalid: true }));
  assert.deepEqual(loadChatHistory(storage), []);
});

test('clearChatHistory removes saved conversation from storage', () => {
  const storage = new MemoryStorage();
  saveChatHistory(
    [{ id: 'u1', sender: 'user', text: 'Xin chào', time: '09:30' }],
    storage
  );
  assert.equal(loadChatHistory(storage).length, 1);

  assert.equal(clearChatHistory(storage), true);
  assert.deepEqual(loadChatHistory(storage), []);
});

test('knowledge export entries can be imported and merged by id', () => {
  const original = {
    id: 'custom-1',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ và giữ khoảng cách.',
  };
  const updated = { ...original, answer: 'Giảm tốc độ, tránh phanh gấp.' };

  const imported = parseKnowledgeImport(
    JSON.stringify({ ...demiKnowledgeData, qaData: [updated] })
  );
  assert.deepEqual(mergeKnowledgeEntries([original], imported), [updated]);
});

test('malformed saved chat history is not overwritten during initialization', () => {
  const storage = new MemoryStorage();
  storage.setItem(CHAT_STORAGE_KEY, 'not json');

  assert.deepEqual(loadChatHistory(storage), []);
  assert.equal(saveChatHistory([], storage), false);
  assert.equal(storage.getItem(CHAT_STORAGE_KEY), 'not json');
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

  const resetOverrides = getKnowledgeOverrides(
    demiKnowledgeData.qaData,
    demiKnowledgeData.qaData
  );
  assert.deepEqual(resetOverrides, []);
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

test('unknown questions persist without duplicates and clear cleanly', () => {
  const storage = new MemoryStorage();
  assert.equal(recordUnknownQuestion('Câu hỏi chưa biết?', storage), true);
  assert.equal(recordUnknownQuestion('Câu hỏi chưa biết?', storage), true);
  assert.equal(loadUnknownQuestions(storage).length, 1);
  assert.equal(clearUnknownQuestions(storage), true);
  assert.deepEqual(loadUnknownQuestions(storage), []);
});

test('smart export preserves root schema and reports conflicting answers', () => {
  const learned = [{ id: 'learn1', question: 'What is the English alphabet?', keywords: ['english alphabet'], answer: 'Câu trả lời khác' }];
  const report = createKnowledgeExportReport(demiKnowledgeData, learned);
  assert.deepEqual(Object.keys(report.data), Object.keys(demiKnowledgeData));
  assert.deepEqual(report.data.legalSources, demiKnowledgeData.legalSources);
  assert.equal(report.stats.original, demiKnowledgeData.qaData.length);
  assert.ok(report.stats.conflicts >= 0);
});

test('semantic duplicate detection matches high-similarity paraphrases and separates moderate/unrelated topics', () => {
  const a = { question: 'How do I explain an algorithm?' };
  const closeParaphrase = { question: 'How do I explain an algorithm clearly?' };
  const moderateTemplate = { question: 'Explain an algorithm in simple steps?' };
  const unrelated = { question: 'How can I improve my writing?' };
  assert.equal(semanticDuplicate(a, closeParaphrase), true);
  assert.equal(semanticDuplicate(a, moderateTemplate), false);
  assert.equal(semanticDuplicate(a, unrelated), false);
});

test('export conflict resolution lets the user keep either answer', () => {
  const learned = [{ id: 'learn-x', question: 'english alphabet', keywords: ['english alphabet'], answer: 'A different definition.' }];
  assert.equal(semanticDuplicate({ question: 'What is the English alphabet?' }, { question: 'What is English alphabet?' }), true);
  assert.equal(semanticDuplicate({ question: 'What is the English alphabet?' }, { question: 'English alphabet' }), false);
  const report = createKnowledgeExportReport(demiKnowledgeData, learned);
  assert.ok(report.conflicts.length > 0);
  const existing = resolveKnowledgeExportConflicts(demiKnowledgeData, learned, ['keep_existing']);
  assert.equal(existing.conflicts.length, 0);
  const replacement = resolveKnowledgeExportConflicts(demiKnowledgeData, learned, report.conflicts.map(() => 'keep_learned'));
  assert.equal(replacement.conflicts.length, 0);
});

test('keep learned replaces the old answer instead of exporting both answers', () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [{ id: 'stable-id', keywords: ['What is a test algorithm?'], answer: 'Old answer.' }],
  };
  const learned = [{
    id: 'learned-new-id',
    question: 'What is a test algorithm?',
    keywords: ['test algorithm'],
    answer: 'User selected answer.',
  }];
  const report = createKnowledgeExportReport(base, learned);
  assert.equal(report.conflicts.length, 1);
  const resolved = resolveKnowledgeExportConflicts(base, learned, ['keep_learned']);
  assert.equal(resolved.conflicts.length, 0);
  assert.equal(resolved.data.qaData.length, 1);
  assert.equal(resolved.data.qaData[0].id, 'stable-id');
  assert.equal(resolved.data.qaData[0].answer, 'User selected answer.');
  assert.equal(resolved.resolutions[0].previousAnswer, 'Old answer.');
});

test('same-ID imported answer override is applied without reopening a conflict', () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [{ id: 'portable-id', keywords: ['What is portable verification?'], answer: 'Old answer.' }],
  };
  const imported = [{
    id: 'portable-id',
    question: 'What is portable verification?',
    keywords: ['portable verification'],
    answer: 'Verified selected answer.',
  }];
  const report = createKnowledgeExportReport(base, imported);
  assert.equal(report.conflicts.length, 0);
  assert.equal(report.data.qaData.length, 1);
  assert.equal(report.data.qaData[0].answer, 'Verified selected answer.');
  assert.equal(report.resolutions.length, 1);
});

test('knowledge export resolution metadata verifies cross-device content and rejects tampering', async () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [{ id: 'verified-id', keywords: ['What is verified export?'], answer: 'Previous answer.' }],
  };
  const learned = [{
    id: 'different-learned-id',
    question: 'What is verified export?',
    keywords: ['verified export'],
    answer: 'Selected answer.',
  }];
  const report = resolveKnowledgeExportConflicts(base, learned, ['keep_learned']);
  const exported = await createVerifiedKnowledgeExport(report.data, report.resolutions);
  const verified = await verifyKnowledgeExportResolution(exported);
  assert.equal(verified.verified, true);
  assert.equal(verified.resolutions[0].selectedAnswer, 'Selected answer.');
  const tampered = {
    ...exported,
    qaData: (exported.qaData as Array<{ id: string, keywords: string[], answer: string }>).map((item) => ({ ...item, answer: 'Tampered answer.' })),
  };
  await assert.rejects(verifyKnowledgeExportResolution(tampered), /không khớp|không hợp lệ/);

  for (const choice of ['keep_existing', 'skip']) {
    const decision = resolveKnowledgeExportConflicts(base, learned, [choice]);
    const portable = await createVerifiedKnowledgeExport(decision.data, decision.resolutions);
    const restored = await verifyKnowledgeExportResolution(portable);
    assert.equal(restored.resolutions[0].action, choice);
  }
});

test('learning snapshots can restore unknown and history data', () => {
  const storage = new MemoryStorage();
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Câu hỏi?' }, storage);
  const snapshot = createLearningSnapshot(storage);
  assert.equal(clearUnknownQuestions(storage), true);
  assert.equal(clearLearningHistory(storage), true);
  assert.equal(restoreLearningSnapshot(snapshot, storage), true);
  assert.equal(loadUnknownQuestions(storage).length, 1);
  assert.equal(loadLearningHistory(storage).length, 1);
});

test('malformed localStorage values are handled safely', () => {
  const storage = new MemoryStorage();
  storage.setItem(UNKNOWN_QUESTIONS_KEY, '{}');
  storage.setItem('custom_learning_history', '{}');
  assert.deepEqual(loadUnknownQuestions(storage), []);
  assert.deepEqual(loadLearningHistory(storage), []);
  assert.equal(recordUnknownQuestion('Câu hỏi mới?', storage), false);
  assert.equal(storage.getItem(UNKNOWN_QUESTIONS_KEY), '{}');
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
  assert.equal(resolved.data.qaData.length, 1);
  assert.equal(resolved.data.qaData[0].id, base.qaData[0].id);
  assert.equal(resolved.data.qaData[0].answer, learned[0].answer);
  assert.equal(resolved.data.qaData[0].sourceNote, base.qaData[0].sourceNote);
});

test('rejects learned backup entries that are not approved', () => {
  const storage = new MemoryStorage();
  const warnings: string[] = [];
  const backup = createFullBackup(demiKnowledgeData, storage, {
    [LEARNED_KEY]: [{
      id: 'pending',
      question: 'Câu hỏi chưa duyệt?',
      answer: 'Câu trả lời chưa duyệt.',
      status: 'pending',
    }],
  }, { versions: [], reviews: [] }, {
    onWarning: (warning) => warnings.push(warning),
  });
  assert.deepEqual((backup.storage as Record<string, TestStorageValue>)[LEARNED_KEY], []);
  assert.equal(warnings.length > 0, true);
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
  const storage = new MemoryStorage();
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
    Object.keys(report.data.qaData.at(-1) as object).sort(),
    ['id', 'keywords', 'answer'].sort(),
  );
});

test('chat history preserves original unknown-question metadata after reload', () => {
  const storage = new MemoryStorage();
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
  assert.equal(resolved.data.qaData.length, 1);
  assert.equal(resolved.data.qaData[0].id, base.qaData[0].id);
  assert.equal(resolved.data.qaData[0].answer, learned[0].answer);
  assert.equal(resolved.data.qaData[0].legalNote, 'Không được xóa trường này.');
});

test('snapshot restore rolls back earlier writes when a later localStorage write fails', () => {
  const backing = new MemoryStorage();
  backing.setItem(UNKNOWN_QUESTIONS_KEY, JSON.stringify([{ question: 'Old unknown' }]));
  backing.setItem('custom_learning_history', JSON.stringify([{ action: 'old' }]));

  let failOnce = true;
  const storage = {
    getItem: (key: string) => backing.getItem(key),
    removeItem: (key: string) => backing.removeItem(key),
    setItem: (key: string, value: string) => {
      if (key === 'custom_learning_history' && failOnce) {
        failOnce = false;
        throw new Error('simulated quota error');
      }
      backing.setItem(key, value);
    },
  };
  const snapshot = {
    learned: [],
    unknown: [{ question: 'New unknown' }],
    history: [{ action: 'new' }],
  };

  assert.equal(restoreLearningSnapshot(snapshot, storage), false);
  assert.deepEqual(loadUnknownQuestions(backing), [{ question: 'Old unknown' }]);
  assert.deepEqual(loadLearningHistory(backing), [{ action: 'old' }]);
});

test('delete one learning history entry without changing unknown data', () => {
  const storage = new MemoryStorage();
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Mục một' }, storage);
  recordLearningHistory({ action: 'edit', question: 'Mục hai' }, storage);

  assert.equal(deleteLearningHistoryEntry(0, storage), true);
  assert.equal(loadLearningHistory(storage).length, 1);
  assert.equal(loadLearningHistory(storage)[0].question, 'Mục một');
  assert.equal(loadUnknownQuestions(storage).length, 1);
  assert.equal(deleteLearningHistoryEntry(9, storage), false);
});

test('clear all learning history while preserving unknown data', () => {
  const storage = new MemoryStorage();
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Mục một' }, storage);

  assert.equal(clearLearningHistory(storage), true);
  assert.deepEqual(loadLearningHistory(storage), []);
  assert.equal(loadUnknownQuestions(storage).length, 1);
});

test('clearing unknown questions preserves prior history so the clear action can be undone', () => {
  const storage = new MemoryStorage();
  recordUnknownQuestion('Question?', storage);
  recordLearningHistory({ action: 'learn', question: 'Question?' }, storage);
  const before = createLearningSnapshot(storage);
  assert.equal(clearUnknownQuestions(storage), true);
  assert.deepEqual(loadUnknownQuestions(storage), []);
  assert.equal(loadLearningHistory(storage).length, 1);
  assert.equal(restoreLearningSnapshot({ learned: [], unknown: [], history: [null] }, storage), false);
  assert.equal(restoreLearningSnapshot(before, storage), true);
  assert.equal(loadUnknownQuestions(storage).length, 1);
});

test('full backup exports portable JSON from overrides and restores active storage while purging deprecated mirrors', () => {
  const storage = new MemoryStorage();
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
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Câu hỏi được dạy?' }, storage);
  saveLearningSettings({ learningCount: 12 }, storage);

  const backup = createFullBackup(demiKnowledgeData, storage, {
    [CUSTOM_KNOWLEDGE_KEY]: custom,
    [CUSTOM_KNOWLEDGE_BASE_KEY]: null,
    [LEARNED_KEY]: learned,
  });
  assert.equal(backup.format, 'demi-backup');
  assert.equal(backup.schemaVersion, 2);
  assert.deepEqual(backup.knowledgeHistory, { versions: [], reviews: [] });
  assert.deepEqual(backup.bundledKnowledge, demiKnowledgeData);
  const backupStorage = backup.storage as Record<string, TestStorageValue>;
  assert.equal(backupStorage[CHAT_STORAGE_KEY].length, 1);
  assert.equal(backupStorage[LEARNED_KEY][0].source, 'user_learning');
  assert.equal(backupStorage[CUSTOM_KNOWLEDGE_KEY][0].id, 'custom-backup');
  assert.equal(backupStorage[LEARNING_SETTINGS_KEY].learningCount, 12);

  const parsed = parseFullBackup(JSON.stringify(backup));
  storage.setItem(LEARNED_KEY, JSON.stringify([{ id: 'stale-mirror', question: 'S?', answer: 'S.' }]));
  clearChatHistory(storage);
  assert.equal(restoreFullBackup(parsed, storage), true);
  assert.equal(storage.getItem(LEARNED_KEY), null);
  assert.equal(loadChatHistory(storage)[0].text, 'Xin chào');
  assert.equal(loadUnknownQuestions(storage)[0].question, 'Câu chưa biết?');
  assert.equal(loadLearningHistory(storage)[0].question, 'Câu hỏi được dạy?');
  assert.equal(loadLearningSettings(storage).learningCount, 12);
});

test('full backup reads schema v1 and defaults missing knowledge history safely', () => {
  const backup = createFullBackup(demiKnowledgeData, new MemoryStorage());
  const parsedV1 = parseFullBackup(JSON.stringify({ ...backup, schemaVersion: 1, knowledgeHistory: undefined }));
  assert.equal(parsedV1.schemaVersion, 2);
  assert.deepEqual(parsedV1.knowledgeHistory, { versions: [], reviews: [] });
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
  const backup = createFullBackup(demiKnowledgeData, new MemoryStorage(), {}, history);
  assert.deepEqual(parseFullBackup(JSON.stringify(backup)).knowledgeHistory, history);
  assert.throws(() => parseFullBackup(JSON.stringify({
    ...backup,
    knowledgeHistory: { versions: [{ ...history.versions[0], status: 'deleted' }], reviews: [] },
  })), /lịch sử kiến thức/);
});

test('full backup uses authoritative SQLite overrides and ignores stale or malformed deprecated localStorage mirrors', () => {
  const storage = new MemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_KEY, '{broken-custom-mirror');
  storage.setItem(LEARNED_KEY, '{broken-learned-mirror');

  const withoutOverrides = createFullBackup(demiKnowledgeData, storage);
  assert.equal((withoutOverrides.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_KEY], null);
  assert.equal((withoutOverrides.storage as Record<string, TestStorageValue>)[LEARNED_KEY], null);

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
    [LEARNED_KEY]: learned,
  });

  const backupStorage = backup.storage as Record<string, TestStorageValue>;
  assert.deepEqual(backupStorage[CUSTOM_KNOWLEDGE_KEY], custom);
  assert.deepEqual(backupStorage[LEARNED_KEY], learned);
  const parsedStorage = parseFullBackup(JSON.stringify(backup)).storage as Record<string, TestStorageValue>;
  assert.deepEqual(parsedStorage[LEARNED_KEY], learned);
});

test('full backup rejects unknown schema versions and malformed storage without writing', () => {
  const storage = new MemoryStorage();
  const backup = createFullBackup(demiKnowledgeData, storage);
  assert.throws(
    () => parseFullBackup(JSON.stringify({ ...backup, schemaVersion: 999 })),
    /phiên bản backup/
  );
  const malformed = {
    ...backup,
    storage: { ...backup.storage, [LEARNED_KEY]: [{ id: 'broken' }] },
  };
  assert.throws(() => parseFullBackup(JSON.stringify(malformed)), /không hợp lệ/);
  saveLearningSettings({ learningCount: 4 }, storage);
  assert.equal(restoreFullBackup(malformed, storage), false);
  assert.deepEqual(loadLearningSettings(storage), { learningCount: 4 });
});

test('full backup restore rolls back all earlier storage writes on quota failure', () => {
  const backing = new MemoryStorage();
  saveChatHistory([{ id: 'old-chat', sender: 'user', text: 'Cũ', time: '08:00' }], backing);
  saveLearningSettings({ learningCount: 2 }, backing);
  const backupStorage = new MemoryStorage();
  saveChatHistory([{ id: 'new-chat', sender: 'user', text: 'Mới', time: '09:00' }], backupStorage);
  saveLearningSettings({ learningCount: 99 }, backupStorage);
  const backup = createFullBackup(demiKnowledgeData, backupStorage);
  let failOnce = true;
  const storage = {
    getItem: (key: string) => backing.getItem(key),
    removeItem: (key: string) => backing.removeItem(key),
    setItem: (key: string, value: string) => {
      if (key === LEARNING_SETTINGS_KEY && failOnce) {
        failOnce = false;
        throw new Error('simulated quota error');
      }
      backing.setItem(key, value);
    },
  };
  assert.equal(restoreFullBackup(backup, storage), false);
  assert.equal(loadChatHistory(backing)[0].id, 'old-chat');
  assert.deepEqual(loadLearningSettings(backing), { learningCount: 2 });
});

test('full backup validation no longer truncates learned/custom data at 1000/500 entries', () => {
  const storage = new MemoryStorage();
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

  const backup = createFullBackup(demiKnowledgeData, storage, {
    [LEARNED_KEY]: learned,
    [CUSTOM_KNOWLEDGE_KEY]: custom,
  });
  const parsed = parseFullBackup(JSON.stringify(backup));
  const parsedStorage = parsed.storage as Record<string, TestStorageValue>;
  assert.equal(parsedStorage[LEARNED_KEY].length, 1001);
  assert.equal(parsedStorage[CUSTOM_KNOWLEDGE_KEY].length, 501);
});

test('full backup preserves demi_atgt_custom_knowledge_base_v1 override formats cleanly while ignoring deprecated localStorage', () => {
  const baseSignature = JSON.stringify(demiKnowledgeData);
  const storage = new MemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, 'ignored-stale-local-storage');

  // 1. Default backup export does not read deprecated CUSTOM_KNOWLEDGE_BASE_KEY from localStorage
  const warningsDefault: string[] = [];
  const defaultBackup = createFullBackup(demiKnowledgeData, storage, {}, { versions: [], reviews: [] }, {
    onWarning: (warning) => warningsDefault.push(warning),
  });
  assert.equal((defaultBackup.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY], null);
  assert.deepEqual(warningsDefault, []);

  // 2. JSON string override preserves string without warnings
  const stringBackup = createFullBackup(demiKnowledgeData, storage, {
    [CUSTOM_KNOWLEDGE_BASE_KEY]: baseSignature,
  });
  assert.equal((stringBackup.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY], baseSignature);

  // 3. Empty string, whitespace, and null literal overrides
  assert.equal(
    (createFullBackup(demiKnowledgeData, storage, { [CUSTOM_KNOWLEDGE_BASE_KEY]: '' }).storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY],
    '',
  );
  assert.equal(
    (createFullBackup(demiKnowledgeData, storage, { [CUSTOM_KNOWLEDGE_BASE_KEY]: '   ' }).storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY],
    '   ',
  );
  assert.equal(
    (createFullBackup(demiKnowledgeData, storage, { [CUSTOM_KNOWLEDGE_BASE_KEY]: null }).storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY],
    null,
  );

  // 4. Object override / legacy parsed object is normalized to canonical JSON string with warning
  //    without mutating underlying storage (pure export).
  const warningsFromObject: string[] = [];
  const untouchedStorage = new MemoryStorage();
  untouchedStorage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, 'raw-preserved-value');
  untouchedStorage.setItem(UNKNOWN_QUESTIONS_KEY, '{broken-legacy-json');
  const setItemCalls: string[] = [];
  const removeItemCalls: string[] = [];
  const spyStorage: Storage = {
    get length() { return untouchedStorage.length; },
    clear: () => untouchedStorage.clear(),
    key: (index: number) => untouchedStorage.key(index),
    getItem: (key: string) => untouchedStorage.getItem(key),
    setItem: (key: string, value: string) => {
      setItemCalls.push(key);
      untouchedStorage.setItem(key, value);
    },
    removeItem: (key: string) => {
      removeItemCalls.push(key);
      untouchedStorage.removeItem(key);
    },
  };
  const objectBackup = createFullBackup(
    demiKnowledgeData,
    spyStorage,
    { [CUSTOM_KNOWLEDGE_BASE_KEY]: { version: 1, legacy: true } as unknown as string },
    { versions: [], reviews: [] },
    { onWarning: (warning) => warningsFromObject.push(warning) }
  );
  assert.equal(
    (objectBackup.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY],
    JSON.stringify({ version: 1, legacy: true })
  );
  assert.equal(warningsFromObject.some((w) => w.includes(CUSTOM_KNOWLEDGE_BASE_KEY)), true);
  assert.deepEqual(setItemCalls, []);
  assert.deepEqual(removeItemCalls, []);
  assert.equal(untouchedStorage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'raw-preserved-value');
  assert.equal(untouchedStorage.getItem(UNKNOWN_QUESTIONS_KEY), '{broken-legacy-json');
});

test('full backup normalizes legacy fields and filters corrupted records with warnings while keeping import strict', async () => {
  const storage = new MemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, JSON.stringify(demiKnowledgeData));
  storage.setItem(CHAT_STORAGE_KEY, JSON.stringify([
    { id: 'ok-1', sender: 'user', text: 'Xin chào', time: '09:00' },
    { sender: 'bot', text: 'Thiếu id' },
    null,
  ]));
  storage.setItem(UNKNOWN_QUESTIONS_KEY, '{corrupted-json');
  storage.setItem('custom_learning_history', JSON.stringify([
    { action: 'learn', question: 'Hợp lệ' },
    { invalid: true },
  ]));
  storage.setItem(LEARNING_SETTINGS_KEY, JSON.stringify({ learningCount: 'bad-count', mode: 'manual' }));

  const legacyCustom = [
    {
      id: '  custom-legacy-1  ',
      title: 'Biển báo cấm',
      content: 'Không đi vào đường cấm.',
      category: 'traffic',
      keywords: [],
    },
    {
      id: 'custom-too-many-kw',
      answer: 'Trả lời dài hợp lệ.',
      keywords: Array.from({ length: 35 }, (_, i) => `kw-${i}`),
    },
    { id: '', answer: 'Broken without id' },
  ];
  const legacyLearned = [
    {
      id: 'learned-legacy-1',
      title: 'Câu hỏi dùng title?',
      content: 'Câu trả lời dùng content.',
      category: 'general',
      status: 'published',
      createdAt: 'not-a-date',
      keywords: ['  từ khóa  ', 'từ khóa', ''],
    },
    {
      id: 'learned-pending',
      question: 'Bản ghi đang chờ duyệt?',
      answer: 'Chưa duyệt.',
      status: 'pending',
    },
    { id: 'learned-broken', question: '', answer: 'Thiếu câu hỏi' },
  ];

  const warnings: string[] = [];
  const backup = createFullBackup(
    demiKnowledgeData,
    storage,
    {
      [CUSTOM_KNOWLEDGE_KEY]: legacyCustom,
      [LEARNED_KEY]: legacyLearned,
    },
    {
      versions: [{ invalid: true }],
      reviews: [{ proposalId: 'bad-review' }],
    },
    { onWarning: (warning) => warnings.push(warning) }
  );

  const backupStorage = backup.storage as Record<string, TestStorageValue>;
  assert.equal(backupStorage[CHAT_STORAGE_KEY].length, 1);
  assert.deepEqual(backupStorage[UNKNOWN_QUESTIONS_KEY], []);
  assert.equal(backupStorage.custom_learning_history.length, 1);
  assert.deepEqual(backupStorage[LEARNING_SETTINGS_KEY], { mode: 'manual' });
  assert.equal(backupStorage[CUSTOM_KNOWLEDGE_KEY].length, 2);
  assert.equal(backupStorage[CUSTOM_KNOWLEDGE_KEY][0].categoryId, 'traffic');
  assert.equal(backupStorage[CUSTOM_KNOWLEDGE_KEY][1].keywords.length, 30);
  assert.equal(backupStorage[LEARNED_KEY].length, 1);
  assert.equal(backupStorage[LEARNED_KEY][0].status, 'approved');
  assert.equal(backupStorage[LEARNED_KEY][0].categoryId, 'general');
  assert.deepEqual(backupStorage[LEARNED_KEY][0].keywords, ['từ khóa']);
  assert.deepEqual(backup.knowledgeHistory, { versions: [], reviews: [] });
  assert.ok(warnings.length >= 6);

  // Strict import parser still rejects malformed backup payloads.
  assert.throws(() => parseFullBackup(JSON.stringify({
    ...backup,
    storage: { ...backup.storage, [CUSTOM_KNOWLEDGE_BASE_KEY]: { notAString: true } },
  })), /demi_atgt_custom_knowledge_base_v1/);

  // End-to-end exportFullBackup surfaces warnings when the store has legacy records without keywords
  await deleteKnowledgeDatabase();
  await putKnowledgeRecords([{
    id: 'idb-custom-1',
    question: 'Câu hỏi tùy chỉnh trong IDB?',
    answer: 'Câu trả lời từ IDB.',
    keywords: Array.from({ length: 34 }, (_, i) => `tag-${i}`),
    category: 'tech',
  }], { source: 'custom' });
  const exportWarnings: string[] = [];
  const exported = await exportFullBackup(demiKnowledgeData, storage, {
    onWarnings: (items: string[]) => exportWarnings.push(...items),
  });
  assert.equal((exported.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_KEY].length, 1);
  assert.equal((exported.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_KEY][0].keywords.length, 30);
  assert.ok(exportWarnings.length > 0);
});

test('exportFullBackup exports custom/learned from the SQLite generation store while ignoring deprecated localStorage mirrors', async () => {
  await deleteKnowledgeDatabase();
  const backing = new MemoryStorage();
  backing.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, 'ignored-deprecated-signature');
  backing.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify([{
    id: 'ls-custom-ignored',
    keywords: ['bị bỏ qua'],
    answer: 'Không được xuất từ localStorage.',
  }]));
  backing.setItem(LEARNED_KEY, JSON.stringify([{
    id: 'ls-learned-ignored',
    question: 'Bị bỏ qua?',
    answer: 'Không được xuất từ localStorage.',
    keywords: ['bị bỏ qua'],
    status: 'approved',
  }]));

  await putKnowledgeRecords([{
    id: 'idb-only-custom',
    keywords: ['indexeddb'],
    answer: 'Xuất từ IndexedDB.',
  }], { source: 'custom' });
  await putKnowledgeRecords([{
    id: 'idb-only-learned',
    question: 'Xuất từ IndexedDB?',
    answer: 'Đúng.',
    keywords: ['indexeddb'],
    status: 'approved',
  }], { source: 'learned' });

  const writeOps: string[] = [];
  const spyStorage: Storage = {
    get length() { return backing.length; },
    clear: () => {
      writeOps.push('clear');
      backing.clear();
    },
    key: (index: number) => backing.key(index),
    getItem: (key: string) => backing.getItem(key),
    setItem: (key: string, value: string) => {
      writeOps.push(`set:${key}`);
      backing.setItem(key, value);
    },
    removeItem: (key: string) => {
      writeOps.push(`remove:${key}`);
      backing.removeItem(key);
    },
  };

  const exported = await exportFullBackup(demiKnowledgeData, spyStorage);
  assert.deepEqual(writeOps, []);
  assert.equal(backing.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'ignored-deprecated-signature');
  const exportedStorage = exported.storage as Record<string, TestStorageValue>;
  assert.equal(exportedStorage[CUSTOM_KNOWLEDGE_KEY].length, 1);
  assert.equal(exportedStorage[CUSTOM_KNOWLEDGE_KEY][0].id, 'idb-only-custom');
  assert.equal(exportedStorage[LEARNED_KEY].length, 1);
  assert.equal(exportedStorage[LEARNED_KEY][0].id, 'idb-only-learned');
  assert.equal(exportedStorage[CUSTOM_KNOWLEDGE_BASE_KEY], null);
});

test('full backup filters corrupted records inside storageOverrides for demi_atgt_custom_knowledge_base_v1', () => {
  const storage = new MemoryStorage();

  // 1. Raw JSON snapshot override with corrupted qaData, suggestedQuestions, and legalSources records
  const rawCorruptedSnapshot = JSON.stringify({
    suggestedQuestions: [
      { id: 'sq-ok', topic: 'Chung', question: 'Hợp lệ?' },
      { id: '', topic: 'Lỗi', question: 'Thiếu id' },
    ],
    legalSources: [
      { id: 'ls-ok', title: 'Nguồn chuẩn', url: 'https://example.com', effectiveDate: '2026-01-01' },
      { id: 'ls-bad', title: 'URL sai', url: 'ftp://invalid.local', effectiveDate: '2026-01-01' },
    ],
    qaData: [
      { id: 'qa-ok', keywords: ['hợp lệ'], answer: 'Nội dung chuẩn.' },
      { id: '', keywords: ['lỗi'], answer: 'Thiếu mã.' },
      null,
    ],
  });

  const snapshotWarnings: string[] = [];
  const snapshotBackup = createFullBackup(demiKnowledgeData, storage, {
    [CUSTOM_KNOWLEDGE_BASE_KEY]: rawCorruptedSnapshot,
  }, { versions: [], reviews: [] }, {
    onWarning: (warning) => snapshotWarnings.push(warning),
  });
  const parsedSnapshotSig = JSON.parse((snapshotBackup.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY] as unknown as string);
  assert.equal(parsedSnapshotSig.suggestedQuestions.length, 1);
  assert.equal(parsedSnapshotSig.legalSources.length, 1);
  assert.equal(parsedSnapshotSig.qaData.length, 1);
  assert.equal(parsedSnapshotSig.qaData[0].id, 'qa-ok');
  assert.equal(snapshotWarnings.some((w) => w.includes(CUSTOM_KNOWLEDGE_BASE_KEY)), true);

  // 2. Parsed object override containing corrupted array entries
  const overrideWarnings: string[] = [];
  const overrideBackup = createFullBackup(
    demiKnowledgeData,
    storage,
    {
      [CUSTOM_KNOWLEDGE_BASE_KEY]: [
        { id: 'arr-ok', keywords: ['ok'], answer: 'Tốt' },
        { id: 'arr-bad', keywords: [], answer: '' },
      ] as unknown as string,
    },
    { versions: [], reviews: [] },
    { onWarning: (warning) => overrideWarnings.push(warning) }
  );
  const parsedOverrideSig = JSON.parse((overrideBackup.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY] as unknown as string);
  assert.equal(parsedOverrideSig.length, 1);
  assert.equal(parsedOverrideSig[0].id, 'arr-ok');
  assert.equal(overrideWarnings.some((w) => w.includes(CUSTOM_KNOWLEDGE_BASE_KEY)), true);

  // 3. Malformed JSON string override starting with '{' preserves string safely and emits warning
  const brokenWarnings: string[] = [];
  const brokenBackup = createFullBackup(demiKnowledgeData, storage, {
    [CUSTOM_KNOWLEDGE_BASE_KEY]: '{"qaData":[{"id":"truncated"',
  }, { versions: [], reviews: [] }, {
    onWarning: (warning) => brokenWarnings.push(warning),
  });
  assert.equal((brokenBackup.storage as Record<string, TestStorageValue>)[CUSTOM_KNOWLEDGE_BASE_KEY], '{"qaData":[{"id":"truncated"');
  assert.equal(brokenWarnings.some((w) => w.includes(CUSTOM_KNOWLEDGE_BASE_KEY)), true);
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

test('sqlite generation writes reject duplicate IDs even when records are prenormalized', async () => {
  await deleteKnowledgeDatabase();
  const db = await initSqliteKnowledgeDb();
  if (!db) throw new Error('SQLite knowledge store must initialize for the duplicate-ID regression test.');
  const generationId = 'generation-prenormalized-duplicates';
  try {
    sqliteCreateBuildingGeneration(db, { generationId });
    const record = {
      id: 'duplicate-prenormalized',
      source: 'learned',
      question: 'Câu hỏi gốc',
      answer: 'Câu trả lời gốc',
      vectorKeys: ['cau', 'hoi'],
      normalizedQuestion: 'cau hoi goc',
      normalizedAliases: [],
      tokens: ['cau', 'hoi'],
      status: 'approved',
    };
    await assert.rejects(
      sqlitePutRecordsToGeneration(db, generationId, [
        record,
        { ...record, answer: 'Câu trả lời khác' },
      ], { prenormalized: true }),
      /Duplicate record identity in generation batch/,
    );
    assert.equal(sqliteGetGenerationManifest(db, generationId)?.recordCount, 0);
  } finally {
    await deleteKnowledgeDatabase();
  }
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


// Lazy-loading checks share the main Node test suite to keep repository files lean.
const modules = [
  './infrastructure/workers/llm.worker.ts',
  './engines/engines.ts',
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

test('uses the pinned Gemma 3 270M Instruct ONNX model and removes legacy models completely', async () => {
  const catalog = await readFile(new URL('./engines/engines.ts', import.meta.url), 'utf8');
  const worker = await readFile(new URL('./infrastructure/workers/llm.worker.ts', import.meta.url), 'utf8');
  const learningFeature = await readFile(new URL('./features/chat/ChatComponents.tsx', import.meta.url), 'utf8');
  const chatComponents = await readFile(new URL('./features/chat/ChatComponents.tsx', import.meta.url), 'utf8');

  assert.match(catalog, /DEFAULT_MODEL_ID = ['"]onnx-community\/gemma-3-270m-it-ONNX['"]/);
  assert.match(catalog, /shortLabel:\s*['"]Gemma 3 270M['"]/);
  assert.doesNotMatch(catalog, /Qwen2\.5-0\.5B/);
  assert.doesNotMatch(catalog, /LEGACY_LLM_MODELS/);
  assert.doesNotMatch(catalog, /Qwen3-0\.6B-ONNX/);
  assert.doesNotMatch(worker, /LEGACY_LLM_MODELS/);
  assert.match(worker, /clear_pipeline_cache/);
  assert.match(worker, /DISALLOWED_DTYPES = new Set\(\['fp32'\]\)/);
  assert.equal(learningFeature.includes('Xóa mô hình Gemma 3 270M ONNX (gemma-3-270m-it-ONNX) khỏi trình duyệt?'), true);
  assert.match(learningFeature, /Xóa mô hình gemma-3-270m-it-ONNX/);
  assert.doesNotMatch(learningFeature, /Qwen/i);
  assert.doesNotMatch(chatComponents, /Qwen/i);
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
      .map((r) => `${r.source}:${r.id}:${r.answer}`);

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
      .map((r) => `${r.source}:${r.id}`);
    const vectors = (await searchKnowledgeVectors('cơ sở dữ liệu trình duyệt', { source: 'bundled', limit: 5 }))
      .map((item) => `${item.record.source}:${item.record.id}`);
    const hybrid = (await searchKnowledgeHybridCandidates('indexeddb', { maxCandidates: 10, source: 'bundled' }))
      .map((r) => `${r.source}:${r.id}`);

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

    const vTimeline = (await getKnowledgeVersions('learned-1', { source: 'learned' }))
      .map((v) => `${v.status}:${v.content.answer}`);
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
      .map((v) => v.status);

    await setKnowledgeMetadata('parity-user-pref', { theme: 'dark' });
    const metaVal = await getKnowledgeMetadata('parity-user-pref');
    await assert.rejects(
      setKnowledgeMetadata(GENERATION_CUTOVER_KEY, { mode: 'generation' }),
      /reserved for database lifecycle management/i,
    );

    return {
      skippedBulk,
      byIds,
      page1Ids: page1.records.map((r) => r.id),
      page1HasMore: page1.hasMore,
      page2Ids: page2.records.map((r) => r.id),
      page2HasMore: page2.hasMore,
      filteredPageIds: filteredPage.records.map((r) => r.id),
      listedIds: listed.records.map((r) => r.id),
      listedTotal: listed.total,
      listedFilteredIds: listedFiltered.records.map((r) => r.id),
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
      reviewPageStatuses: reviewPage.records.map((r) => r.status).sort(),
      postDeleteCounts,
      deletedVersions,
      metaVal,
    };
  }

  test('active generation mode produces exact behavioral parity across default and snapshot generations', async () => {
    await deleteKnowledgeDatabase();
    const initialSnapshot = await runApiGroupWorkload();

    await deleteKnowledgeDatabase();
    const database = await openKnowledgeDatabase();
    sqliteCreateBuildingGeneration(database, { generationId: 'parity-gen-1', reason: 'parity-test' });
    await sqliteMarkGenerationReady(database, 'parity-gen-1', {
      expectedRecordCount: 0,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
    });
    const cutover = await enableGenerationCutover({ generationId: 'parity-gen-1' });
    assert.equal(cutover.cutover.mode, 'generation');
    assert.equal(cutover.cutover.activeGenerationId, 'parity-gen-1');
    const switchedSnapshot = await runApiGroupWorkload();

    assert.deepEqual(switchedSnapshot, initialSnapshot);
  });
});

describe('generation snapshot cutover, rollback, and recovery matrix', () => {
  beforeEach(async () => {
    await deleteKnowledgeDatabase();
  });

  test('snapshot cutover preserves all records, exact versionIds, reviews, and checksum across generations', async () => {
    await putKnowledgeRecords([
      { id: 'base-1', question: 'Câu gốc một?', answer: 'Đáp án gốc một.' },
      { id: 'base-2', question: 'Câu gốc hai?', answer: 'Đáp án gốc hai.' },
    ], { source: 'learned' });
    await putKnowledgeRecord({
      id: 'to-update',
      question: 'Sẽ cập nhật trước snapshot?',
      answer: 'Giá trị ban đầu.',
    }, { source: 'learned' });
    await putKnowledgeRecord({
      id: 'to-delete',
      question: 'Sẽ xóa trước snapshot?',
      answer: 'Bị xóa trước cutover.',
    }, { source: 'learned' });
    const pConcurrent = await createKnowledgeReviewProposal({
      recordId: 'to-update',
      source: 'learned',
      proposedRecord: { question: 'Sẽ cập nhật trước snapshot?', answer: 'Đã duyệt.' },
    });
    await resolveKnowledgeReviewProposal(pConcurrent.proposalId, 'accept');
    await deleteKnowledgeRecord('to-delete', { source: 'learned' });
    await replaceKnowledgePack('pack.Concurrent', [
      { id: 'cp-1', question: 'Gói snapshot?', answer: 'Có mặt trong snapshot.' },
    ]);

    const expectedVersions = await getKnowledgeVersions('to-update', { source: 'learned' });
    const cutover = await enableGenerationCutover({ verifyChecksum: true });
    assert.equal(cutover.cutover.mode, 'generation');
    assert.equal(cutover.health.ok, true);

    const snapshotVersions = await getKnowledgeVersions('to-update', { source: 'learned' });
    assert.deepEqual(
      snapshotVersions.map((v) => ({ versionId: v.versionId, status: v.status, answer: v.content.answer })),
      expectedVersions.map((v) => ({ versionId: v.versionId, status: v.status, answer: v.content.answer })),
    );

    await putKnowledgeRecord({
      id: 'live-dw-1',
      question: 'Ghi trực tiếp trong generation?',
      answer: 'Lần 1.',
    }, { source: 'learned' });
    await putKnowledgeRecord({
      id: 'live-dw-1',
      question: 'Ghi trực tiếp trong generation?',
      answer: 'Lần 2.',
    }, { source: 'learned' });
    const liveProp = await createKnowledgeReviewProposal({
      recordId: 'live-dw-1',
      source: 'learned',
      proposedRecord: { question: 'Ghi trực tiếp trong generation?', answer: 'Lần 3 qua review.' },
    });
    await resolveKnowledgeReviewProposal(liveProp.proposalId, 'accept');

    const liveVers = await getKnowledgeVersions('live-dw-1', { source: 'learned' });
    assert.equal(liveVers.length, 3);
    const acceptedRevs = await getKnowledgeReviewProposals({ status: 'accepted' });
    assert.equal(acceptedRevs.length, 2);
  });

  async function buildStreamBlob(records: Array<Record<string, unknown>>) {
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
    // 1. Seed initial records & snapshot to verified generation g1 with history & pending reviews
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
    await enableGenerationCutover();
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
    // [SQLITE] Generation fixtures and the abort injection target the SQLite
    // store: metadata writes inside the activation transaction throw, so
    // BEGIN IMMEDIATE rolls back and the prior pointer survives.
    const sqliteDb = await initSqliteKnowledgeDb();
    assert.ok(sqliteDb);
    sqliteCreateBuildingGeneration(sqliteDb, { generationId: 'abort-target', reason: 'abort-test' });
    await sqliteMarkGenerationReady(sqliteDb, 'abort-target', {
      expectedRecordCount: 0,
      expectedVersionCount: 0,
      expectedReviewCount: 0,
    });
    await withSqliteStatementFailure(
      (sql) => /INSERT OR REPLACE INTO metadata/i.test(sql),
      'Simulated activation transaction abort',
      async () => {
        await assert.rejects(
          enableGenerationCutover({ generationId: 'abort-target' }),
        );
      },
    );
    assert.equal((await getGenerationCutoverConfig()).activeGenerationId, gen1Id);
    assert.equal((await sqliteGetGenerationManifest(sqliteDb, 'abort-target'))?.state, 'ready');
    assert.equal(sqliteDeleteGenerationById(sqliteDb, 'abort-target'), true);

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
    const events: Array<Parameters<Parameters<typeof onGenerationChange>[0]>[0]> = [];
    const unsubscribe = onGenerationChange((evt) => events.push(evt));
    const sqliteEvents: Array<Record<string, unknown>> = [];
    const unsubscribeSqlite = onSqliteGenerationEvent((evt) => sqliteEvents.push(evt));
    const validG2Blob = await buildStreamBlob([
      { id: 'restored-2', source: 'learned', question: 'Bản ghi thế hệ hai?', answer: 'Dữ liệu g2.' },
    ]);
    const restoredG2 = await restoreKnowledgeStreamToGeneration(validG2Blob, {
      replaceSources: ['learned'],
      retainCount: 1,
    });
    assert.equal(restoredG2.committed, true);
    assert.equal((await getGenerationCutoverConfig()).activeGenerationId, restoredG2.generationId);
    assert.equal((await sqliteGetGenerationManifest(sqliteDb, gen1Id))?.state, 'retained');
    // BroadcastChannel delivery is a macrotask; the synchronous SQLite commit
    // path no longer yields the event loop the way IDB transactions did.
    await new Promise((resolve) => setImmediate(resolve));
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
    assert.equal(
      sqliteEvents.some((event) => event.rollback === true && event.generationId === gen1Id),
      true,
      'SQLite generation subscribers must receive rollback events.',
    );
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
    // [SQLITE] putKnowledgeRecordsSqlite guards the pinned pointer revision
    // inside its IMMEDIATE transaction and throws GENERATION_CHANGED.
    await assert.rejects(
      putKnowledgeRecordsSqlite(sqliteDb, [{
        id: 'stale-write',
        question: 'Quá hạn?',
        answer: 'Phải từ chối.',
      }], { source: 'learned', expectedPointerRevision: restoredG2.pointerRevision }),
      (err: Error & { code?: string }) => err.code === 'GENERATION_CHANGED',
    );
    unsubscribe();
    unsubscribeSqlite();

    // 6. Scenario 6 & 8: Interrupted building/validating restore generation cleanup preserves active & retained
    // [SQLITE] Create a stale validating restore generation directly in SQLite.
    sqliteCreateBuildingGeneration(sqliteDb, {
      generationId: 'stale-validating',
      reason: 'staged-restore',
      createdAt: '2020-01-01T00:00:00.000Z',
    });
    const markValidating = sqliteDb.prepare(
      "UPDATE knowledge_generations SET state = 'validating' WHERE generationId = ?"
    );
    markValidating.bind(['stale-validating']);
    markValidating.step();
    markValidating.finalize();

    const cleaned = await cleanupIncompleteKnowledgeRestores({ olderThanMs: 1000 });
    assert.ok(cleaned >= 1);
    assert.equal(await sqliteGetGenerationManifest(sqliteDb, 'stale-validating'), null);
    assert.ok(await sqliteGetGenerationManifest(sqliteDb, gen1Id));
    assert.ok(await sqliteGetGenerationManifest(sqliteDb, restoredG2.generationId));

    // Scenario 9 (part B): Bootstrap auto-recovery falls back cleanly to healthy retained generation when active generation is corrupt
    // Corrupt active generation gen1Id by deleting its only record directly from knowledge_records
    const corruptDelete = sqliteDb.prepare(
      'DELETE FROM knowledge_records WHERE generationId = ? AND source = ? AND id = ?'
    );
    corruptDelete.bind([gen1Id, 'learned', 'initial-1']);
    corruptDelete.step();
    corruptDelete.finalize();

    const fakeSearchClient = createStubSearchClient();
    await withGlobalWindow(async () => {
      await initializeDemi({
        knowledgeData: { qaData: [] },
        baseDataSignature: 'recovery-sig',
        searchClient: fakeSearchClient as unknown as StubSearchClient,
      });
    });
    const recoveredCutover = await getGenerationCutoverConfig();
    assert.equal(recoveredCutover.mode, 'generation');
    assert.equal(recoveredCutover.activeGenerationId, restoredG2.generationId);
  });
});

test('4-way conflict resolution separates replace, keep_separate, keep_existing, skip and supports deleteOld across duplicate IDs and near-meaning entries', async () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [
      {
        id: 'helmet-law',
        keywords: ['xe máy không đội mũ bảo hiểm bị phạt bao nhiêu'],
        answer: 'Phạt 400.000 - 600.000 đồng (Điều 7).',
        legalNote: 'Nghị định 168/2024/NĐ-CP',
      },
      {
        id: 'dup-target',
        keywords: ['tốc độ tối đa trong khu dân cư'],
        answer: 'Tối đa 50 km/h với đường hai chiều.',
      },
    ],
  };

  const learned = [
    {
      id: 'learn-red-light',
      question: 'Xe máy không đội mũ bảo hiểm bị phạt bao nhiêu tiền?',
      keywords: ['xe máy không đội mũ bảo hiểm bị phạt bao nhiêu'],
      answer: 'Phạt 4 - 6 triệu đồng và trừ 4 điểm GPLX.',
    },
    {
      id: 'learn-helmet-update',
      question: 'Xe máy không đội mũ bảo hiểm bị phạt bao nhiêu?',
      keywords: ['xe máy không đội mũ bảo hiểm'],
      answer: 'Phạt 400.000 - 600.000 đồng cả người ngồi sau.',
    },
    {
      id: 'dup-target',
      question: 'Biển báo cấm đi ngược chiều có hình gì?',
      keywords: ['biển báo cấm đi ngược chiều'],
      answer: 'Biển tròn nền đỏ gạch ngang trắng.',
    },
    {
      id: 'learn-unrelated',
      question: 'Nồng độ cồn xe máy mức 1 phạt bao nhiêu?',
      keywords: ['nồng độ cồn xe máy'],
      answer: 'Phạt 2 - 3 triệu đồng và trừ 4 điểm GPLX.',
    },
  ];

  const report = createKnowledgeExportReport(base, learned);
  assert.equal(report.conflicts.length, 3);
  assert.equal(report.stats.added, 1);

  const resolved = resolveKnowledgeExportConflicts(base, learned, [
    { action: 'keep_separate', deleteOld: true },
    { action: 'keep_existing', deleteOld: true },
    'skip',
  ]);
  assert.equal(resolved.conflicts.length, 0);
  assert.equal(resolved.stats.added, 2);
  assert.equal(resolved.stats.skipped, 2);
  assert.equal(resolved.data.qaData.some((item: { id: string }) => item.id === 'helmet-law'), false);
  assert.equal(resolved.data.qaData.some((item: { id: string }) => item.id === 'learn-red-light'), true);
  assert.equal(resolved.data.qaData.some((item: { id: string }) => item.id === 'dup-target'), true);
  assert.equal(resolved.data.qaData.some((item: { id: string }) => item.id === 'learn-unrelated'), true);

  const exported = await createVerifiedKnowledgeExport(resolved.data, resolved.resolutions);
  const verified = await verifyKnowledgeExportResolution(exported);
  assert.equal(verified.verified, true);
  const separateResolution = verified.resolutions.find((item: { action: string }) => item.action === 'keep_separate');
  assert.equal(separateResolution.deleteOld, true);
  assert.equal(separateResolution.deletedRecordId, 'helmet-law');

  const tamperedReinserted = {
    ...exported,
    qaData: [...(exported.qaData as unknown[]), base.qaData[0]],
  };
  await assert.rejects(
    verifyKnowledgeExportResolution(tamperedReinserted),
    /Bản ghi cũ được đánh dấu xóa vẫn tồn tại|Checksum SHA-256/
  );
});

test('cross-device Import/Export syncs user deleteOld choices, handles repeated imports, preserves unrelated learned answers, and rolls back when Learned write fails after Custom succeeds', async () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [
      {
        id: 'law-helmet',
        keywords: ['xe máy không đội mũ bảo hiểm'],
        answer: 'Mức phạt cũ 200.000 đồng.',
      },
      {
        id: 'law-speed',
        keywords: ['xe máy chạy quá tốc độ'],
        answer: 'Mức phạt tốc độ cơ bản.',
      },
    ],
  };

  const resetStoresForDevice = async (
    customRecords: Record<string, unknown>[],
    learnedRecords: Record<string, unknown>[],
  ) => {
    await resetDeviceKnowledgeStores({
      baseQaData: base.qaData,
      baseSignature: 'dev-sig',
      customRecords,
      learnedRecords,
    });
    await setKnowledgeMetadata('knowledge-export-resolutions-v1', { keepExisting: [] });
  };

  // Device A setup: 2 conflicting learned entries + 1 same-question-different-answer entry
  await resetStoresForDevice([], [
    {
      id: 'learn-red-light',
      question: 'Xe máy không đội mũ bảo hiểm hoặc vượt đèn đỏ?',
      keywords: ['xe máy không đội mũ bảo hiểm', 'vượt đèn đỏ'],
      answer: 'Vượt đèn đỏ phạt 4 - 6 triệu đồng.',
      status: 'approved',
    },
    {
      id: 'learn-speed-kept',
      question: 'Xe máy chạy quá tốc độ bị phạt thế nào?',
      keywords: ['xe máy chạy quá tốc độ'],
      answer: 'Mức phạt tốc độ đề xuất chưa xóa.',
      status: 'approved',
    },
  ]);

  const repliesA: string[] = [];
  let refreshedOnA = 0;
  let exportReviewA: ReviewStateRecord | null = null as ReviewStateRecord | null;

  await withMockExportDownload(async ({ getLastJson }) => {
    const controllerA = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'dev-sig',
      setExportReview: (next) => { exportReviewA = next as ReviewStateRecord | null; },
      appendBotReply: (msg: string) => repliesA.push(msg),
      refreshLearnedKnowledge: async () => { refreshedOnA += 1; },
    });

    await controllerA.exportKnowledge();
    assert.equal(exportReviewA?.conflicts?.length, 2);

    // Choose keep_separate + deleteOld on first conflict, keep_existing (without deleteOld) on second
    await controllerA.resolveExport([
      { action: 'keep_separate', deleteOld: true },
      'keep_existing',
    ]);
    assert.ok(refreshedOnA >= 1);
    const exportedJson = getLastJson();
    assert.ok(exportedJson);
    const exportedObj = JSON.parse(exportedJson);
    assert.equal(exportedObj.qaData.some((item: { id: string }) => item.id === 'law-helmet'), false);
    assert.equal(exportedObj.qaData.some((item: { id: string }) => item.id === 'learn-red-light'), true);

    // Device A: old learned record deleted per decision; keep_existing entry stays in learned AND won't re-conflict on re-export
    const remainingOnA = await getAllLearnedKnowledge();
    assert.equal(remainingOnA.some((item) => item.id === 'learn-red-light'), false);
    assert.equal(remainingOnA.some((item) => item.id === 'learn-speed-kept'), true);
    exportReviewA = null;
    await controllerA.exportKnowledge();
    assert.equal(exportReviewA, null);

    // Device B setup: still has old bundled law-helmet, plus a matching learned entry AND an unrelated answer for the same question
    await resetStoresForDevice([], [
      {
        id: 'devb-red-light',
        question: 'Xe máy không đội mũ bảo hiểm hoặc vượt đèn đỏ?',
        keywords: ['vượt đèn đỏ'],
        answer: 'Vượt đèn đỏ phạt 4 - 6 triệu đồng.',
        status: 'approved',
      },
      {
        id: 'devb-other-answer',
        question: 'Xe máy không đội mũ bảo hiểm hoặc vượt đèn đỏ?',
        keywords: ['mũ bảo hiểm'],
        answer: 'Câu trả lời khác cần được giữ nguyên.',
        status: 'approved',
      },
    ]);

    const repliesB: string[] = [];
    let refreshedOnB = 0;
    const controllerB = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'dev-sig',
      appendBotReply: (msg: string) => repliesB.push(msg),
      refreshLearnedKnowledge: async () => { refreshedOnB += 1; },
    });

    const importFile = { size: exportedJson.length, text: async () => exportedJson };
    await controllerB.handleKnowledgeImport({
      currentTarget: { files: [importFile], value: 'chosen.json' },
    });
    // Repeated import must remain idempotent
    await controllerB.handleKnowledgeImport({
      currentTarget: { files: [importFile], value: 'chosen.json' },
    });

    assert.ok(refreshedOnB >= 1);
    const customOnB = await getAllCustomKnowledge();
    assert.equal(customOnB.some((item) => item.id === 'learn-red-light'), true);
    assert.equal(customOnB.some((item) => item.id === 'law-helmet'), false);
    const bundledOnB = await getKnowledgeRecordsByIds(['law-helmet'], { source: 'bundled' });
    assert.equal(bundledOnB.length, 0);

    const learnedOnB = await getAllLearnedKnowledge();
    assert.equal(learnedOnB.some((item) => item.id === 'devb-red-light'), false);
    assert.equal(learnedOnB.some((item) => item.id === 'devb-other-answer'), true);

    // Partial write failure simulation: Custom succeeds, Learned write fails -> Custom & Bundled roll back cleanly
    await resetStoresForDevice(
      [{ id: 'existing-custom', question: 'Câu tùy chỉnh cũ?', keywords: ['tùy chỉnh cũ'], answer: 'Giữ nguyên khi lỗi.' }],
      [
        {
          id: 'devb-red-light',
          question: 'Xe máy không đội mũ bảo hiểm hoặc vượt đèn đỏ?',
          keywords: ['vượt đèn đỏ'],
          answer: 'Vượt đèn đỏ phạt 4 - 6 triệu đồng.',
          status: 'approved',
        },
      ],
    );

    await withAbortOnRecordDelete('learned', 1, async () => {
      const rollbackReplies: string[] = [];
      const controllerRollback = createTestKnowledgeController({
        knowledgeData: base,
        baseDataSignature: 'dev-sig',
        appendBotReply: (msg: string) => rollbackReplies.push(msg),
      });
      await controllerRollback.handleKnowledgeImport({
        currentTarget: { files: [importFile], value: 'rollback.json' },
      });
      assert.match(rollbackReplies.at(-1) || '', /Không nhập được dữ liệu/);
      const rolledBackCustom = await getAllCustomKnowledge();
      assert.equal(rolledBackCustom.length, 1);
      assert.equal(rolledBackCustom[0].id, 'existing-custom');
      const rolledBackBundled = await getKnowledgeRecordsByIds(['law-helmet'], { source: 'bundled' });
      assert.equal(rolledBackBundled.length, 1);
      const rolledBackLearned = await getAllLearnedKnowledge();
      assert.equal(rolledBackLearned.length, 1);
    });

    // Legacy JSON compatibility (file without demiResolution)
    const legacyJson = JSON.stringify({
      suggestedQuestions: base.suggestedQuestions,
      legalSources: base.legalSources,
      qaData: [
        ...base.qaData,
        { id: 'legacy-imported', keywords: ['câu hỏi legacy'], answer: 'Câu trả lời legacy.' },
      ],
    });
    const legacyResult = await verifyKnowledgeExportResolution(JSON.parse(legacyJson));
    assert.equal(legacyResult.legacy, true);
    assert.equal(legacyResult.verified, false);
    await controllerB.handleKnowledgeImport({
      currentTarget: { files: [{ size: legacyJson.length, text: async () => legacyJson }], value: 'legacy.json' },
    });
    const customAfterLegacy = await getAllCustomKnowledge();
    assert.equal(customAfterLegacy.some((item) => item.id === 'legacy-imported'), true);
  });
});

test('high-speed export handles 400 and 1000 learned questions quickly with progress, cancellation, and conflict resolution parity', async () => {
  const baseData = {
    suggestedQuestions: ['Quy tắc giao thông cơ bản là gì?'],
    qaData: [
      {
        id: 'base-traffic-1',
        keywords: ['quy tắc giao thông đường bộ', 'luật giao thông cơ bản'],
        answer: 'Tuân thủ tín hiệu đèn và đi đúng phần đường.',
      },
      {
        id: 'base-python-1',
        keywords: ['học lập trình python cơ bản', 'ngôn ngữ python'],
        answer: 'Python là ngôn ngữ thông dịch dễ đọc.',
      },
    ],
  };

  const syllables = ['ba', 'ca', 'da', 'fa', 'ga', 'ha', 'ka', 'la', 'ma', 'na', 'pa', 'ra', 'sa', 'ta', 'va', 'xa', 'be', 'ce', 'de', 'fe', 'ge', 'he', 'ke', 'le', 'me', 'ne', 'pe', 're', 'se', 'te', 've', 'xe'];
  const hashWord = (n: number) => `${syllables[n & 31]}${syllables[(n >> 5) & 31]}${syllables[(n >> 10) & 31]}`;

  const makeEntries = (count: number) => Array.from({ length: count }, (_, index) => {
    if (index === 0) {
      return {
        id: 'scale-conflict-traffic',
        question: 'Quy tắc giao thông đường bộ cơ bản gồm những gì?',
        answer: 'Cập nhật quy tắc giao thông đường bộ mới.',
      };
    }
    if (index === 1) {
      return {
        id: 'scale-duplicate-python',
        question: 'học lập trình python cơ bản',
        answer: 'Python là ngôn ngữ thông dịch dễ đọc.',
      };
    }
    const w1 = hashWord(index * 37 + 3);
    const w2 = hashWord(index * 73 + 11);
    const w3 = hashWord(index * 131 + 29);
    const w4 = hashWord(index * 257 + 61);
    return {
      id: `scale-entry-${index}`,
      question: `${w1} ${w2} ${w3} ${w4}`,
      keywords: [`${w2} ${w4}`],
      answer: `Nội dung trả lời chi tiết cho mục số ${index}.`,
    };
  });

  const entries400 = makeEntries(400);
  const start400 = performance.now();
  const report400 = createKnowledgeExportReport(baseData, entries400);
  const elapsed400 = performance.now() - start400;
  assert.ok(elapsed400 < 2000, `400-entry export took ${elapsed400.toFixed(1)}ms`);
  assert.equal(report400.conflicts.length, 1);
  assert.equal(report400.stats.duplicates, 1);
  assert.equal(report400.stats.added, 398);

  const entries1000 = makeEntries(1000);
  const progressEvents: Array<{ processed: number; total: number }> = [];
  const start1000 = performance.now();
  const asyncReport1000 = await createKnowledgeExportReportAsync(baseData, entries1000, {
    chunkSize: 100,
    onProgress: (p: { processed: number; total: number }) => progressEvents.push({ processed: p.processed, total: p.total }),
  });
  const elapsed1000 = performance.now() - start1000;
  assert.ok(elapsed1000 < 3000, `1000-entry async export took ${elapsed1000.toFixed(1)}ms`);
  assert.equal(asyncReport1000.stats.added, 998);
  assert.equal(asyncReport1000.conflicts.length, 1);
  assert.equal(progressEvents.at(-1)?.processed, 1000);

  // Verify precomputedReport reuse resolves cleanly without re-scanning
  const resolved1000 = resolveKnowledgeExportConflicts(
    baseData,
    entries1000,
    [{ action: 'keep_separate', deleteOld: true }],
    asyncReport1000,
  );
  assert.equal(resolved1000.conflicts.length, 0);
  assert.equal(resolved1000.data.qaData.some((item: { id: string }) => item.id === 'base-traffic-1'), false);
  assert.equal(resolved1000.data.qaData.some((item: { id: string }) => item.id === 'scale-conflict-traffic'), true);

  // Verify AbortSignal cancellation stops export promptly
  const abortController = new AbortController();
  abortController.abort();
  await assert.rejects(
    () => createKnowledgeExportReportAsync(baseData, entries1000, { signal: abortController.signal }),
    (error: unknown) => error instanceof Error && error.name === 'AbortError',
  );
});

test('scorePreparedPair matches calculateSimilarity and findBestAnswer scores across Vietnamese pairs', () => {
  const pairs: Array<[string, string]> = [
    ['Vượt đèn đỏ xe máy bị phạt bao nhiêu?', 'vượt đèn đỏ xe máy bị phạt bao nhiêu'],
    ['Mức phạt vượt đèn đỏ xe máy', 'Vượt đèn đỏ xe máy bị phạt tiền bao nhiêu theo quy định mới?'],
    ['Không đội mũ bảo hiểm khi đi xe máy', 'Đi xe mô tô không đội mũ bảo hiểm phạt thế nào?'],
    ['Nấu phở bò truyền thống', 'Quy tắc vượt đèn đỏ ngã tư'],
    ['   ', 'Câu hỏi hợp lệ'],
  ];

  for (const [left, right] of pairs) {
    const similarity = calculateSimilarity(left, right);
    const preparedScore = scorePreparedPair(prepareComparableText(left), prepareComparableText(right));
    assert.equal(preparedScore, similarity);

    if (left.trim() && right.trim()) {
      const result = findBestAnswer(left, [{
        id: 'pair-entry',
        question: right,
        keywords: [],
        answer: 'Nội dung tham chiếu.',
        status: 'approved',
      }], { highThreshold: 0.62, mediumThreshold: 0.38 });
      if (result.status !== 'unknown') {
        assert.equal(result.score, similarity);
      }
    }
  }
});

test('applyResolutionMutations rolls back previously deleted bundled records if a later bundled deletion fails', async () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [
      { id: 'bundled-a', keywords: ['câu hỏi gốc a'], answer: 'Đáp án gốc A.' },
      { id: 'bundled-b', keywords: ['câu hỏi gốc b'], answer: 'Đáp án gốc B.' },
    ],
  };

  await deleteKnowledgeDatabase();
  await replaceKnowledgeSource('bundled', base.qaData);
  await replaceAllCustomKnowledge([
    { id: 'existing-custom', question: 'Câu tùy chỉnh?', keywords: ['tùy chỉnh'], answer: 'Giữ nguyên.' },
  ]);
  await replaceAllLearnedKnowledge([
    { id: 'existing-learned', question: 'Câu đã học?', keywords: ['đã học'], answer: 'Giữ nguyên học.', status: 'approved' },
  ]);

  const exported = await createVerifiedKnowledgeExport(
    {
      suggestedQuestions: base.suggestedQuestions,
      legalSources: base.legalSources,
      qaData: [
        { id: 'learn-new-a', keywords: ['câu hỏi mới a'], answer: 'Đáp án mới A.' },
        { id: 'learn-new-b', keywords: ['câu hỏi mới b'], answer: 'Đáp án mới B.' },
      ],
    },
    [
      {
        action: 'keep_separate',
        recordId: 'learn-new-a',
        question: 'Câu hỏi mới A?',
        previousAnswer: 'Đáp án gốc A.',
        selectedAnswer: 'Đáp án mới A.',
        deleteOld: true,
        deletedRecordId: 'bundled-a',
      },
      {
        action: 'keep_separate',
        recordId: 'learn-new-b',
        question: 'Câu hỏi mới B?',
        previousAnswer: 'Đáp án gốc B.',
        selectedAnswer: 'Đáp án mới B.',
        deleteOld: true,
        deletedRecordId: 'bundled-b',
      },
    ]
  );
  const exportedJson = JSON.stringify(exported);

  const replies: string[] = [];
  await withAbortOnRecordDelete('bundled', 2, async () => {
    const controller = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'rollback-sig',
      appendBotReply: (msg: string) => replies.push(msg),
    });

    await controller.handleKnowledgeImport({
      currentTarget: {
        files: [{ size: exportedJson.length, text: async () => exportedJson }],
        value: 'partial-bundled.json',
      },
    });
  });

  assert.match(replies.at(-1) || '', /Không nhập được dữ liệu/);
  const bundledAfter = await getKnowledgeRecordsByIds(['bundled-a', 'bundled-b'], { source: 'bundled' });
  assert.equal(bundledAfter.length, 2);
  const customAfter = await getAllCustomKnowledge();
  assert.equal(customAfter.length, 1);
  assert.equal(customAfter[0].id, 'existing-custom');
});

test('computeTextDiff preserves exact text reconstruction and isolates changed tokens', () => {
  const before = 'Demi hỗ trợ tra cứu nhanh trên thiết bị.';
  const after = 'Demi hỗ trợ tra cứu cục bộ rất nhanh trên thiết bị.';
  const { beforeSegments, afterSegments } = computeTextDiff(before, after);

  assert.equal(beforeSegments.map((s) => s.text).join(''), before);
  assert.equal(afterSegments.map((s) => s.text).join(''), after);
  assert.equal(afterSegments.some((s) => s.type === 'added' && s.text.includes('cục')), true);
});

test('getKnowledgeBrowserPage filters across sources and categories with cursor pagination', async () => {
  await deleteKnowledgeDatabase();
  await replaceKnowledgeSource('bundled', [
    { id: 'b-1', question: 'Đèn đỏ dừng lại?', answer: 'Đúng, dừng trước vạch.', categoryId: 'traffic', keywords: ['đèn đỏ'] },
  ]);
  await replaceAllCustomKnowledge([
    { id: 'c-1', question: 'TypeScript là gì?', answer: 'Ngôn ngữ có kiểu tĩnh.', categoryId: 'programming', keywords: ['typescript'] },
  ]);
  await replaceAllLearnedKnowledge([
    { id: 'l-1', question: 'Vượt đèn đỏ bị phạt?', answer: 'Có thể bị xử phạt.', categoryId: 'traffic', keywords: ['đèn đỏ'], status: 'approved' },
    { id: 'l-2', question: 'Xin chào Demi?', answer: 'Chào bạn.', categoryId: 'general', keywords: ['xin chào'], status: 'approved' },
  ]);

  const trafficAll = await getKnowledgeBrowserPage({ source: 'all', categoryId: 'traffic', limit: 1 });
  assert.equal(trafficAll.records.length, 1);
  assert.equal(trafficAll.hasMore, true);
  assert.equal(trafficAll.nextCursor, 'all:3:');
  assert.equal(matchesRecordCategory(trafficAll.records[0], 'traffic'), true);

  const page2 = await getKnowledgeBrowserPage({
    source: 'all',
    categoryId: 'traffic',
    limit: 5,
    afterId: trafficAll.nextCursor,
  });
  assert.equal(page2.records.length, 1);
  assert.equal(page2.hasMore, false);
  assert.equal(page2.nextCursor, null);
  assert.notEqual(page2.records[0].id, trafficAll.records[0].id);

  await assert.rejects(
    () => getKnowledgeBrowserPage({ source: 'all', limit: 0 }),
    RangeError,
  );
  await assert.rejects(
    () => getKnowledgeBrowserPage({ source: 'all', limit: -2 }),
    RangeError,
  );

  const customProgramming = await getKnowledgeBrowserPage({ source: 'custom', categoryId: 'programming' });
  assert.equal(customProgramming.records.length, 1);
  assert.equal(getRecordCategory(customProgramming.records[0]), 'programming');
});

test('saveChatHistory and loadChatHistory preserve citation and generation speed metadata', () => {
  const storage = new MemoryStorage();
  const saved = saveChatHistory([
    {
      id: 'msg-101',
      sender: 'bot',
      text: 'Kết quả phản hồi.',
      time: '09:15',
      aiMode: 'llm',
      knowledgeSource: 'learned',
      tokensPerSec: 18.45,
      tokenCount: 42,
      stopped: true,
      citations: [
        {
          id: 'cit-1',
          question: 'Nguồn tham khảo?',
          answer: 'Nội dung nguồn.',
          source: 'learned',
          categoryId: 'general',
          score: 0.91,
        },
      ],
    },
  ], storage);
  assert.equal(saved, true);

  const loaded = loadChatHistory(storage);
  assert.equal(loaded.length, 1);
  assert.equal(loaded[0].aiMode, 'llm');
  assert.equal(loaded[0].tokensPerSec, 18.45);
  assert.equal(loaded[0].stopped, true);
  assert.equal(loaded[0].citations?.length, 1);
  assert.equal(loaded[0].citations?.[0].question, 'Nguồn tham khảo?');

  const citations = buildMessageCitations(
    {
      status: 'matched',
      answer: '',
      question: '',
      score: 0.88,
      entry: {
        id: 'cit-1',
        question: 'Nguồn tham khảo?',
        answer: 'Nội dung nguồn.',
        source: 'learned',
        categoryId: 'general',
      },
    },
    [],
    'nguồn tham khảo'
  );
  assert.equal(citations.length, 1);
  assert.match(HELP_COMMAND_MESSAGE, /Ctrl\/Cmd \+ K/);
});

test('normalizes /learn and merged export keywords to 1..30 case-insensitive valid items and avoids repeated conflict titles', async () => {
  const longWords = Array.from({ length: 42 }, (_, idx) => `tuKhoa_${idx + 1}`).join(' ');
  const longQuestion = `Đây là câu hỏi rất dài vượt quá giới hạn thông thường với nhiều từ khóa ${longWords}?`;
  const learnedResult = learnFromCommand(`${longQuestion} | Câu trả lời chuẩn hóa mới.`, []);
  assert.equal(learnedResult.ok, true);
  assert.equal(learnedResult.reviewRequired, false);
  assert.ok(learnedResult.entry.keywords.length >= 1);
  assert.ok(learnedResult.entry.keywords.length <= 30);
  assert.ok(learnedResult.entry.keywords.every((kw: string) => kw.length > 0 && kw.length <= 120));

  const punctuationOnly = learnFromCommand('??? | Câu trả lời cho dấu hỏi.', []);
  assert.equal(punctuationOnly.ok, true);
  assert.deepEqual(punctuationOnly.entry.keywords, ['???']);

  const normalizedMixed = normalizeRecordKeywords(
    ['Xin chào', 'xin chào', 'XIN CHÀO', 'Từ mới', 'từ mới', 'x'.repeat(130)],
    { fallbackText: 'Xin chào' },
  );
  assert.deepEqual(normalizedMixed, ['Xin chào', 'Từ mới']);

  const base = {
    ...demiKnowledgeData,
    qaData: [
      {
        id: 'existing-topic',
        keywords: ['Quy trình kiểm thử phần mềm?', 'quy', 'trình', 'kiểm', 'thử', 'phần', 'mềm', 'CŨ'],
        answer: 'Quy trình kiểm thử cũ.',
      },
    ],
  };

  const learnedEntries = [
    learnedResult.entry,
    {
      id: 'learn-conflict-topic',
      question: 'Quy trình kiểm thử phần mềm?',
      keywords: ['quy', 'trình', 'kiểm', 'thử', 'PHẦN', 'MỀM', 'mới', ...Array.from({ length: 30 }, (_, i) => `kw_${i}`)],
      answer: 'Quy trình kiểm thử mới đã cập nhật.',
    },
  ];

  const report = createKnowledgeExportReport(base, learnedEntries);
  assert.equal(report.conflicts.length, 1);
  // Conflict existing title must not concatenate lowercase keyword tokens after the primary question.
  assert.equal(report.conflicts[0].existing?.question, 'Quy trình kiểm thử phần mềm?');
  assert.equal(
    getRecordDisplayQuestion({
      question: 'Quy trình kiểm thử phần mềm? quy trình kiểm thử phần mềm',
      keywords: ['Quy trình kiểm thử phần mềm?', 'quy', 'trình', 'kiểm', 'thử', 'phần', 'mềm'],
    }),
    'Quy trình kiểm thử phần mềm?',
  );

  const resolved = resolveKnowledgeExportConflicts(base, learnedEntries, [{ action: 'replace', deleteOld: true }]);
  assert.equal(resolved.conflicts.length, 0);
  const replacedItem = resolved.data.qaData.find((item: { id: string }) => item.id === 'existing-topic');
  assert.ok(replacedItem);
  assert.ok(replacedItem.keywords.length >= 1 && replacedItem.keywords.length <= 30);
  assert.equal(replacedItem.keywords[0], 'Quy trình kiểm thử phần mềm?');
  assert.equal(replacedItem.keywords.filter((k: string) => k.toLowerCase() === 'mềm').length, 1);

  const verifiedExport = await createVerifiedKnowledgeExport(resolved.data, resolved.resolutions);
  const reimported = parseKnowledgeFile(JSON.stringify(verifiedExport));
  assert.equal(reimported.qaData.length, (verifiedExport.qaData as unknown[]).length);
  const verified = await verifyKnowledgeExportResolution(reimported);
  assert.equal(verified.verified, true);
});

test('replace + deleteOld overwrites record keeping old ID in JSON and removes old records from local stores on export and import', async () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [
      {
        id: 'law-helmet',
        keywords: ['xe máy không đội mũ bảo hiểm'],
        answer: 'Mức phạt cũ 200.000 đồng.',
      },
    ],
  };

  await resetDeviceKnowledgeStores({
    baseQaData: base.qaData,
    baseSignature: 'replace-sig',
    learnedRecords: [
      {
        id: 'learn_helmet_new',
        question: 'Xe máy không đội mũ bảo hiểm bị phạt bao nhiêu?',
        keywords: ['xe máy', 'không đội mũ bảo hiểm'],
        answer: 'Mức phạt mới 400.000 - 600.000 đồng.',
        status: 'approved',
      },
    ],
  });

  await withMockExportDownload(async ({ getLastJson }) => {
    let exportReview: ReviewStateRecord | null = null as ReviewStateRecord | null;
    const controllerA = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'replace-sig',
      setExportReview: (next) => { exportReview = next as ReviewStateRecord | null; },
    });

    await controllerA.exportKnowledge();
    assert.equal(exportReview?.conflicts?.length, 1);

    await controllerA.resolveExport([{ action: 'replace', deleteOld: true }]);
    const exportedJson = getLastJson();
    assert.ok(exportedJson);
    const parsedExport = JSON.parse(exportedJson);
    assert.equal(parsedExport.qaData.length, 1);
    assert.equal(parsedExport.qaData[0].id, 'law-helmet');
    assert.equal(parsedExport.qaData[0].answer, 'Mức phạt mới 400.000 - 600.000 đồng.');
    assert.equal(parsedExport.qaData.some((item: { id: string }) => item.id === 'learn_helmet_new'), false);

    // Local stores on Device A: old learned and old bundled records removed; custom holds overwritten record
    const learnedOnA = await getAllLearnedKnowledge();
    assert.equal(learnedOnA.length, 0);
    const bundledOnA = await getKnowledgeRecordsByIds(['law-helmet'], { source: 'bundled' });
    assert.equal(bundledOnA.length, 0);
    const customOnA = await getAllCustomKnowledge();
    assert.equal(customOnA.length, 1);
    assert.equal(customOnA[0].id, 'law-helmet');
    assert.equal(customOnA[0].answer, 'Mức phạt mới 400.000 - 600.000 đồng.');

    // Re-importing on Device B removes old bundled/learned records and keeps overwritten record
    await resetDeviceKnowledgeStores({
      baseQaData: base.qaData,
      baseSignature: 'replace-sig',
      learnedRecords: [
        {
          id: 'learn_device_b_old',
          question: 'Xe máy không đội mũ bảo hiểm bị phạt bao nhiêu?',
          keywords: ['xe máy'],
          answer: 'Mức phạt cũ 200.000 đồng.',
          status: 'approved',
        },
      ],
    });

    const controllerB = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'replace-sig',
    });
    await controllerB.handleKnowledgeImport({
      currentTarget: {
        files: [{ size: exportedJson.length, text: async () => exportedJson }],
        value: 'demi-knowledge.json',
      },
    });

    const bundledOnB = await getKnowledgeRecordsByIds(['law-helmet'], { source: 'bundled' });
    assert.equal(bundledOnB.length, 0);
    const learnedOnB = await getAllLearnedKnowledge();
    assert.equal(learnedOnB.length, 0);
    const customOnB = await getAllCustomKnowledge();
    assert.equal(customOnB.length, 1);
    assert.equal(customOnB[0].id, 'law-helmet');
    assert.equal(customOnB[0].answer, 'Mức phạt mới 400.000 - 600.000 đồng.');
  });
});

test('handles special-char-only, whitespace-only, >120-char questions, empty keywords, and missing-field JSON safely', async () => {
  // 1. Whitespace-only questions are rejected by /learn and export candidate validation
  const whitespaceLearn = learnFromCommand('   \n\t  | Trả lời hợp lệ.');
  assert.equal(whitespaceLearn.ok, false);

  // 2. Special-char-only questions (<120 chars and >120 chars) produce bounded valid keywords and stay distinct
  assert.equal(areQuestionsEquivalent('???', '@@@'), false);
  assert.equal(areQuestionsEquivalent('???', '???'), true);
  assert.equal(areQuestionsEquivalent('Mức phạt đèn đỏ?', 'mức phạt đèn đỏ'), true);

  const shortSymbolLearn = learnFromCommand('???!!!@@@ | Giải thích ký hiệu.');
  assert.equal(shortSymbolLearn.ok, true);
  if (shortSymbolLearn.ok) {
    assert.deepEqual(shortSymbolLearn.entry.keywords, ['???!!!@@@']);
  }

  const longSymbolQuestion = '!@#$%'.repeat(40); // 200 chars of special characters
  const longSymbolLearn = learnFromCommand(`${longSymbolQuestion} | Trả lời cho chuỗi ký tự đặc biệt dài.`);
  assert.equal(longSymbolLearn.ok, true);
  if (longSymbolLearn.ok) {
    assert.equal(longSymbolLearn.entry.keywords?.length, 1);
    assert.ok((longSymbolLearn.entry.keywords?.[0]?.length || 0) <= 120);
  }

  // 3. Unbroken single token >120 chars falls back to a valid <=120 char keyword
  const longUnbrokenToken = 'a'.repeat(200);
  const longTokenLearn = learnFromCommand(`${longUnbrokenToken} | Trả lời token dài.`);
  assert.equal(longTokenLearn.ok, true);
  if (longTokenLearn.ok) {
    assert.equal(longTokenLearn.entry.keywords?.length, 1);
    assert.equal(longTokenLearn.entry.keywords?.[0]?.length, 120);
  }

  // 4. Empty keywords array on a learned entry still exports with 1..30 valid keywords and passes re-import
  const base = { ...demiKnowledgeData, qaData: [] };
  const learnedEntries = [
    ...(shortSymbolLearn.ok ? [shortSymbolLearn.entry] : []),
    ...(longSymbolLearn.ok ? [longSymbolLearn.entry] : []),
    ...(longTokenLearn.ok ? [longTokenLearn.entry] : []),
    {
      id: 'learn_empty_kw',
      question: 'Câu hỏi có mảng từ khóa rỗng ban đầu?',
      keywords: [],
      answer: 'Câu trả lời cho mục không có từ khóa sẵn.',
      status: 'approved',
    },
  ];
  const report = createKnowledgeExportReport(base, learnedEntries);
  assert.equal(report.conflicts.length, 0);
  assert.equal(report.data.qaData.length, 4);
  for (const item of report.data.qaData) {
    assert.ok(Array.isArray(item.keywords) && item.keywords.length >= 1 && item.keywords.length <= 30);
    for (const kw of item.keywords) {
      assert.ok(typeof kw === 'string' && kw.trim().length > 0 && kw.length <= 120);
    }
  }
  const verifiedExport = await createVerifiedKnowledgeExport(report.data, report.resolutions);
  const reimported = parseKnowledgeFile(JSON.stringify(verifiedExport));
  assert.equal(reimported.qaData.length, 4);

  // 5. Importing JSON with missing required fields or invalid demiResolution fails cleanly
  assert.throws(() => parseKnowledgeFile(JSON.stringify({ suggestedQuestions: [], qaData: [] })), /cấu trúc/);
  assert.throws(
    () => parseKnowledgeFile(JSON.stringify({ ...base, qaData: [{ id: 'missing-kw', answer: 'Trả lời.' }] })),
    /từ khóa hợp lệ/,
  );
  assert.throws(
    () => parseKnowledgeFile(JSON.stringify({ ...base, qaData: [{ id: 'empty-kw', keywords: [], answer: 'Trả lời.' }] })),
    /từ khóa hợp lệ/,
  );
  assert.throws(
    () => parseKnowledgeFile(JSON.stringify({ ...base, qaData: [{ id: 'missing-answer', keywords: ['ok'] }] })),
    /câu trả lời/,
  );

  await assert.rejects(
    verifyKnowledgeExportResolution({
      ...base,
      qaData: [{ id: 'rec-1', keywords: ['ok'], answer: 'A' }],
      demiResolution: {
        schemaVersion: 1,
        algorithm: 'SHA-256',
        checksum: 'a'.repeat(64),
        resolutions: [
          {
            action: 'replace',
            recordId: '   ',
            question: 'Câu hỏi',
            previousAnswer: 'Cũ',
            selectedAnswer: 'A',
          },
        ],
      },
    }),
    /sai cấu trúc/,
  );
});

test('verified and conflictResolution metadata default cleanly, drive putKnowledgeRecords replace/skip, and prevent re-conflicts across export/import', async () => {
  await deleteKnowledgeDatabase();

  // 1. normalizeKnowledgeRecord & normalizeGenerationRecord defaults and explicit preservation
  const defaultNorm = normalizeKnowledgeRecord({
    id: 'norm-default',
    question: 'Câu hỏi mặc định?',
    answer: 'Trả lời mặc định.',
  }, 'learned');
  assert.equal(defaultNorm.verified, false);
  assert.equal(defaultNorm.conflictResolution, null);

  const verifiedNorm = normalizeKnowledgeRecord({
    id: 'norm-verified',
    question: 'Câu hỏi đã xác minh?',
    answer: 'Trả lời đã xác minh.',
    verified: true,
    conflictResolution: 'replace',
  }, 'learned');
  assert.equal(verifiedNorm.verified, true);
  assert.equal(verifiedNorm.conflictResolution, 'replace');

  const genDefault = normalizeGenerationRecord({
    id: 'gen-default',
    question: 'Câu hỏi generation mặc định?',
    answer: 'Trả lời generation.',
  }, 'custom');
  assert.equal(genDefault.verified, false);
  assert.equal(genDefault.conflictResolution, null);

  // 2. putKnowledgeRecords honors verified + conflictResolution per record regardless of batch conflictPolicy
  await putKnowledgeRecords([
    {
      id: 'rec-replace-me',
      question: 'Câu hỏi 1?',
      keywords: ['câu hỏi 1'],
      answer: 'Bản cũ 1',
    },
    {
      id: 'rec-keep-me',
      question: 'Câu hỏi 2?',
      keywords: ['câu hỏi 2'],
      answer: 'Bản cũ 2',
    },
    {
      id: 'rec-unverified-keep',
      question: 'Câu hỏi 3?',
      keywords: ['câu hỏi 3'],
      answer: 'Bản cũ 3',
    },
  ], { source: 'custom', conflictPolicy: 'replace' });

  const mixedResult = await putKnowledgeRecords([
    {
      id: 'rec-replace-me',
      question: 'Câu hỏi 1?',
      keywords: ['câu hỏi 1'],
      answer: 'Bản mới đã xác minh',
      verified: true,
      conflictResolution: 'replace',
    },
    {
      id: 'rec-keep-me',
      question: 'Câu hỏi 2?',
      keywords: ['câu hỏi 2'],
      answer: 'Bản muốn ghi đè nhưng phải skip',
      verified: true,
      conflictResolution: 'keep_existing',
    },
    {
      id: 'rec-new-verified-skip',
      question: 'Câu hỏi mới chưa có?',
      keywords: ['câu hỏi mới'],
      answer: 'Bản mới chưa tồn tại nên vẫn ghi',
      verified: true,
      conflictResolution: 'skip',
    },
    {
      id: 'rec-unverified-keep',
      question: 'Câu hỏi 3?',
      keywords: ['câu hỏi 3'],
      answer: 'Bản chưa xác minh bị skip theo conflictPolicy',
      verified: false,
    },
  ], { source: 'custom', conflictPolicy: 'skip' });

  assert.equal(mixedResult.written, 2);
  assert.equal(mixedResult.skipped, 2);

  const afterMixed = await getKnowledgeRecordsByIds(
    ['rec-replace-me', 'rec-keep-me', 'rec-new-verified-skip', 'rec-unverified-keep'],
    { source: 'custom' },
  );
  const byId = new Map(afterMixed.map((item) => [item.id, item]));
  assert.equal(byId.get('rec-replace-me')?.answer, 'Bản mới đã xác minh');
  assert.equal(byId.get('rec-replace-me')?.verified, true);
  assert.equal(byId.get('rec-replace-me')?.conflictResolution, 'replace');
  assert.equal(byId.get('rec-keep-me')?.answer, 'Bản cũ 2');
  assert.equal(byId.get('rec-new-verified-skip')?.answer, 'Bản mới chưa tồn tại nên vẫn ghi');
  assert.equal(byId.get('rec-unverified-keep')?.answer, 'Bản cũ 3');

  // Verify opposite batch conflictPolicy ('replace') still respects verified keep_existing/skip
  const reversePolicyResult = await putKnowledgeRecords([
    {
      id: 'rec-keep-me',
      question: 'Câu hỏi 2?',
      keywords: ['câu hỏi 2'],
      answer: 'Không được phép ghi đè vì keep_existing',
      verified: true,
      conflictResolution: 'keep_existing',
    },
    {
      id: 'rec-unverified-keep',
      question: 'Câu hỏi 3?',
      keywords: ['câu hỏi 3'],
      answer: 'Bản chưa xác minh được ghi đè theo policy replace',
      verified: false,
    },
  ], { source: 'custom', conflictPolicy: 'replace' });
  assert.equal(reversePolicyResult.written, 1);
  assert.equal(reversePolicyResult.skipped, 1);

  const afterReverse = await getKnowledgeRecordsByIds(['rec-keep-me', 'rec-unverified-keep'], { source: 'custom' });
  const reverseById = new Map(afterReverse.map((item) => [item.id, item]));
  assert.equal(reverseById.get('rec-keep-me')?.answer, 'Bản cũ 2');
  assert.equal(reverseById.get('rec-unverified-keep')?.answer, 'Bản chưa xác minh được ghi đè theo policy replace');

  // 3. Export conflict resolution stamps verified: true + conflictResolution and re-export skips conflict prompts
  const base = {
    suggestedQuestions: demiKnowledgeData.suggestedQuestions,
    legalSources: demiKnowledgeData.legalSources,
    qaData: [
      {
        id: 'base-1',
        keywords: ['tốc độ tối đa trong đô thị'],
        answer: '50-60 km/h tùy loại đường.',
      },
      {
        id: 'base-2',
        keywords: ['nồng độ cồn xe máy'],
        answer: 'Cấm tuyệt đối khi điều khiển xe.',
      },
      {
        id: 'base-3',
        keywords: ['vượt đèn đỏ ô tô'],
        answer: 'Phạt tiền theo nghị định hiện hành.',
      },
      {
        id: 'base-4',
        keywords: ['lái xe không bằng lái'],
        answer: 'Phạt tiền và tạm giữ phương tiện.',
      },
    ],
  };

  const learnedForExport = [
    {
      id: 'learn-1',
      question: 'Tốc độ tối đa trong đô thị là bao nhiêu?',
      keywords: ['tốc độ tối đa trong đô thị'],
      answer: 'Cập nhật mới: 50 km/h đường hai chiều.',
    },
    {
      id: 'learn-2',
      question: 'Nồng độ cồn xe máy phạt bao nhiêu?',
      keywords: ['nồng độ cồn xe máy'],
      answer: 'Phạt riêng theo mức độ vi phạm.',
    },
    {
      id: 'learn-3',
      question: 'Vượt đèn đỏ ô tô xử lý?',
      keywords: ['vượt đèn đỏ ô tô'],
      answer: 'Đề xuất khác cần giữ bản cũ.',
    },
    {
      id: 'learn-4',
      question: 'Lái xe không bằng lái phạt sao?',
      keywords: ['lái xe không bằng lái'],
      answer: 'Đề xuất bị bỏ qua.',
    },
  ];

  const initialReport = createKnowledgeExportReport(base, learnedForExport);
  assert.equal(initialReport.conflicts.length, 4);

  const resolved = resolveKnowledgeExportConflicts(
    base,
    learnedForExport,
    ['replace', 'keep_separate', 'keep_existing', 'skip'],
    initialReport,
  );
  assert.equal(resolved.conflicts.length, 0);

  const exportedById = new Map(
    resolved.data.qaData.map((item) => [item.id, item] as const),
  );
  assert.equal(exportedById.get('base-1')?.verified, true);
  assert.equal(exportedById.get('base-1')?.conflictResolution, 'replace');
  assert.equal(exportedById.get('learn-2')?.verified, true);
  assert.equal(exportedById.get('learn-2')?.conflictResolution, 'keep_separate');
  assert.equal(exportedById.get('base-3')?.verified, true);
  assert.equal(exportedById.get('base-3')?.conflictResolution, 'keep_existing');
  assert.equal(exportedById.get('base-4')?.verified, true);
  assert.equal(exportedById.get('base-4')?.conflictResolution, 'skip');

  const signedExport = await createVerifiedKnowledgeExport(resolved.data, resolved.resolutions);
  const verification = await verifyKnowledgeExportResolution(signedExport);
  assert.equal(verification.verified, true);

  // Simulate Machine B re-exporting verified entries vs an unverified conflicting entry
  const machineBEntries = [
    {
      id: 'base-1',
      question: 'Tốc độ tối đa trong đô thị?',
      keywords: exportedById.get('base-1')!.keywords,
      answer: exportedById.get('base-1')!.answer,
      verified: true,
      conflictResolution: 'replace',
    },
    {
      id: 'base-3',
      question: 'Vượt đèn đỏ ô tô bị xử lý ra sao?',
      keywords: ['vượt đèn đỏ ô tô'],
      answer: 'Đề xuất khác nhưng đã đánh dấu keep_existing.',
      verified: true,
      conflictResolution: 'keep_existing',
    },
    {
      id: 'unverified-conflict',
      question: 'Nồng độ cồn xe máy phạt?',
      keywords: ['nồng độ cồn xe máy'],
      answer: 'Bản chưa xác minh vẫn phải báo xung đột.',
      verified: false,
    },
  ];

  const reexportReport = createKnowledgeExportReport(base, machineBEntries);
  assert.equal(reexportReport.conflicts.length, 1);
  assert.equal(reexportReport.conflicts[0].entry.id, 'unverified-conflict');
  const reexportById = new Map(
    reexportReport.data.qaData.map((item) => [item.id, item] as const),
  );
  assert.equal(reexportById.get('base-1')?.answer, 'Cập nhật mới: 50 km/h đường hai chiều.');
  assert.equal(reexportById.get('base-1')?.verified, true);
  assert.equal(reexportById.get('base-3')?.answer, 'Phạt tiền theo nghị định hiện hành.');
  assert.equal(reexportById.get('base-3')?.verified, true);
  assert.equal(reexportById.get('base-3')?.conflictResolution, 'keep_existing');
});

test('verified JSON export stamps all qaData records (base, unconflicted /learn, and resolved conflicts) and preserves them across devices', async () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [
      {
        id: 'base-clean',
        keywords: ['tốc độ tối đa xe máy'],
        answer: 'Tốc độ theo quy định đường bộ.',
      },
      {
        id: 'base-conflict',
        keywords: ['vượt đèn vàng'],
        answer: 'Phải dừng lại trước vạch dừng.',
      },
    ],
  };

  // 1. Conflict-free export via prepareVerifiedExportReport (e.g. only brand-new /learn entries)
  const freshLearn = [
    {
      id: 'learn-brand-new',
      question: 'Biển báo hình tam giác viền đỏ nền vàng là gì?',
      keywords: ['biển báo nguy hiểm'],
      answer: 'Là nhóm biển báo nguy hiểm.',
      status: 'approved',
    },
  ];
  const cleanPrepared = await prepareVerifiedExportReport(base, freshLearn);
  assert.equal(cleanPrepared.report.conflicts.length, 0);
  assert.ok(cleanPrepared.verifiedData);
  assert.equal((cleanPrepared.verifiedData.qaData as unknown[]).length, 3);
  for (const item of cleanPrepared.verifiedData.qaData as Array<Record<string, unknown>>) {
    assert.equal(item.verified, true);
    assert.equal(typeof item.conflictResolution, 'string');
  }
  const cleanById = new Map(
    (cleanPrepared.verifiedData.qaData as Array<Record<string, unknown>>).map((item) => [item.id, item] as const),
  );
  assert.equal(cleanById.get('base-clean')?.conflictResolution, 'keep_existing');
  assert.equal(cleanById.get('base-conflict')?.conflictResolution, 'keep_existing');
  assert.equal(cleanById.get('learn-brand-new')?.conflictResolution, 'replace');

  // 2. Export with both conflict + unconflicted /learn entry via resolveVerifiedExportReport
  const mixedLearned = [
    ...freshLearn,
    {
      id: 'learn-conflict-yellow',
      question: 'Vượt đèn vàng phạt?',
      keywords: ['vượt đèn vàng'],
      answer: 'Vượt đèn vàng xử phạt như vượt đèn đỏ nếu không kịp dừng an toàn.',
      status: 'approved',
    },
  ];
  const initial = await prepareVerifiedExportReport(base, mixedLearned);
  assert.equal(initial.report.conflicts.length, 1);
  assert.equal(initial.verifiedData, null);

  const resolved = await resolveVerifiedExportReport(
    base,
    mixedLearned,
    ['replace'],
    initial.report,
  );
  assert.ok(resolved.verifiedData);
  const resolvedCheck = await verifyKnowledgeExportResolution(resolved.verifiedData);
  assert.equal(resolvedCheck.verified, true);

  const resolvedById = new Map(
    (resolved.verifiedData.qaData as Array<Record<string, unknown>>).map((item) => [item.id, item] as const),
  );
  assert.equal(resolvedById.get('base-clean')?.verified, true);
  assert.equal(resolvedById.get('base-clean')?.conflictResolution, 'keep_existing');
  assert.equal(resolvedById.get('base-conflict')?.verified, true);
  assert.equal(resolvedById.get('base-conflict')?.conflictResolution, 'replace');
  assert.equal(resolvedById.get('learn-brand-new')?.verified, true);
  assert.equal(resolvedById.get('learn-brand-new')?.conflictResolution, 'replace');

  // 3. Full controller round-trip: Machine A Export -> Machine B Import -> Machine B Re-export (no conflict prompts)
  await resetDeviceKnowledgeStores({
    baseQaData: base.qaData,
    baseSignature: 'verify-sig',
    learnedRecords: mixedLearned,
  });

  await withMockExportDownload(async ({ getLastJson, clearLastJson }) => {
    let reviewA: ReviewStateRecord | null = null as ReviewStateRecord | null;
    const controllerA = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'verify-sig',
      setExportReview: (next) => { reviewA = next as ReviewStateRecord | null; },
    });

    await controllerA.exportKnowledge();
    assert.equal(reviewA?.conflicts?.length, 1);

    await controllerA.resolveExport(['replace']);
    const exportA = getLastJson();
    assert.ok(exportA.length > 0);
    const parsedExportA = JSON.parse(exportA);
    assert.ok(parsedExportA.qaData.every((item: { verified?: boolean; conflictResolution?: string }) =>
      item.verified === true && typeof item.conflictResolution === 'string' && item.conflictResolution.length > 0
    ));

    // Same machine re-export without deleteOld must NOT re-prompt conflict
    reviewA = null;
    clearLastJson();
    await controllerA.exportKnowledge();
    assert.equal(reviewA, null);
    assert.ok(getLastJson().length > 0);

    // Machine B fresh DB imports Machine A's exported JSON and re-exports cleanly
    await resetDeviceKnowledgeStores({
      baseQaData: base.qaData,
      baseSignature: 'verify-sig',
    });

    let reviewB: ReviewStateRecord | null = null as ReviewStateRecord | null;
    const controllerB = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'verify-sig',
      setExportReview: (next) => { reviewB = next as ReviewStateRecord | null; },
    });

    await controllerB.handleKnowledgeImport({
      currentTarget: { files: [{ size: exportA.length, text: async () => exportA }], value: 'a.json' },
    });

    const customB = await getAllCustomKnowledge();
    const overrideYellow = customB.find((item) => item.id === 'base-conflict');
    assert.equal(overrideYellow?.verified, true);
    assert.equal(overrideYellow?.conflictResolution, 'replace');

    clearLastJson();
    await controllerB.exportKnowledge();
    assert.equal(reviewB, null);
    const parsedExportB = JSON.parse(getLastJson());
    assert.ok(parsedExportB.qaData.every((item: { verified?: boolean; conflictResolution?: string }) =>
      item.verified === true && typeof item.conflictResolution === 'string' && item.conflictResolution.length > 0
    ));
  });
});

test('export checksum and demiResolution verify cleanly on immediate incognito import even when multiple resolutions touch the same recordId', async () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [
      {
        id: 'target-topic',
        keywords: ['xử lý lỗi đoạn code'],
        answer: 'Câu trả lời gốc.',
      },
      {
        id: 'delete-target',
        keywords: ['hướng dẫn viết email công việc'],
        answer: 'Email gốc.',
      },
    ],
  };

  // Two learned entries matching target-topic + one matching delete-target
  await resetDeviceKnowledgeStores({
    baseQaData: base.qaData,
    baseSignature: 'multi-conflict-sig',
    learnedRecords: [
      {
        id: 'learn-1',
        question: 'Xử lý lỗi đoạn code như thế nào?',
        keywords: ['xử lý lỗi đoạn code'],
        answer: 'Trả lời 1.',
      },
      {
        id: 'learn-2',
        question: 'Cách xử lý lỗi đoạn code nhanh?',
        keywords: ['xử lý lỗi đoạn code'],
        answer: 'Trả lời 2.',
      },
      {
        id: 'learn-3',
        question: 'Hướng dẫn viết email công việc chuyên nghiệp',
        keywords: ['hướng dẫn viết email công việc'],
        answer: 'Email mới thay thế.',
      },
      {
        id: 'learn-4',
        question: 'Hướng dẫn viết email công việc hiệu quả?',
        keywords: ['hướng dẫn viết email công việc'],
        answer: 'Email tách riêng.',
      },
    ],
  });

  await withMockExportDownload(async ({ getLastJson }) => {
    let review: ReviewStateRecord | null = null as ReviewStateRecord | null;
    const controllerA = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'multi-conflict-sig',
      setExportReview: (next) => { review = next as ReviewStateRecord | null; },
    });

    await controllerA.exportKnowledge();
    assert.equal(review?.conflicts?.length, 4);

    // keep_existing then replace on target-topic; replace then keep_separate+deleteOld on delete-target
    await controllerA.resolveExport([
      'keep_existing',
      'replace',
      'replace',
      { action: 'keep_separate', deleteOld: true },
    ]);

    const exportedJsonText = getLastJson();
    assert.ok(exportedJsonText.length > 0);

    const parsedExport = JSON.parse(exportedJsonText);
    const topKeys = Object.keys(parsedExport);
    assert.equal(topKeys[topKeys.length - 1], 'demiResolution');
    assert.ok(parsedExport.qaData.every((item: { verified?: boolean; conflictResolution?: string }) =>
      item.verified === true && typeof item.conflictResolution === 'string' && item.conflictResolution.length > 0
    ));

    // Verify SHA-256 directly matches stamped qaData + normalized resolutions
    const expectedHash = await sha256Hex(
      JSON.stringify({
        qaData: parsedExport.qaData,
        resolutions: parsedExport.demiResolution.resolutions,
      }),
    );
    assert.equal(parsedExport.demiResolution.checksum, expectedHash);

    // Immediate Incognito import into a completely fresh device must succeed with verified resolution
    await resetDeviceKnowledgeStores({
      baseQaData: base.qaData,
      baseSignature: 'multi-conflict-sig',
    });

    const replies: string[] = [];
    const controllerIncognito = createTestKnowledgeController({
      knowledgeData: base,
      baseDataSignature: 'multi-conflict-sig',
      appendBotReply: (msg: string) => replies.push(msg),
    });

    await controllerIncognito.handleKnowledgeImport({
      currentTarget: {
        files: [{ size: exportedJsonText.length, text: async () => exportedJsonText }],
        value: 'demi-knowledge.json',
      },
    });

    assert.equal(replies.length, 1);
    assert.match(replies[0], /đã xác minh và khôi phục quyết định xử lý xung đột/);
    assert.doesNotMatch(replies[0], /Không nhập được dữ liệu/);
  });
});

describe('auditRefactorEdgeCases.test.ts', () => {
  beforeEach(async () => {
    await deleteKnowledgeDatabase();
  });

  test('rejects empty or whitespace-only knowledge, full backup, and streaming NDJSON files cleanly', async () => {
    assert.throws(() => parseKnowledgeFile('   \n\t '), /Tệp JSON rỗng hoặc không có dữ liệu/);
    assert.throws(() => parseFullBackup('   \r\n '), /Tệp backup rỗng hoặc không có dữ liệu/);

    const emptyStreamFile = new Blob(['   \n  \n']);
    await assert.rejects(
      stageKnowledgeRestore(emptyStreamFile),
      /rỗng hoặc không có dữ liệu/i,
    );
  });

  test('serializeJsonBlobAsync formats chunked JSON arrays identically and preserves SHA-256 verification', async () => {
    const base = {
      ...demiKnowledgeData,
      qaData: Array.from({ length: 5 }, (_, idx) => stampVerifiedRecord({
        id: `chunk-item-${idx}`,
        keywords: [`từ khóa ${idx}`],
        answer: `Câu trả lời ${idx}`,
      }, { action: 'keep_existing', verified: true })),
    };
    const resolutions = [
      {
        recordId: 'chunk-item-0',
        action: 'keep_existing',
        question: 'từ khóa 0',
        previousAnswer: 'Câu trả lời 0',
        selectedAnswer: 'Câu trả lời 0',
      },
      {
        recordId: 'chunk-item-1',
        action: 'replace',
        question: 'từ khóa 1',
        previousAnswer: 'Cũ 1',
        selectedAnswer: 'Câu trả lời 1',
      },
      {
        recordId: 'chunk-item-2',
        action: 'skip',
        question: 'từ khóa 2',
        previousAnswer: 'Câu trả lời 2',
        selectedAnswer: null,
      },
    ];

    const verifiedPayload = await createVerifiedKnowledgeExport(base, resolutions);
    const chunkedBlob = await serializeJsonBlobAsync(verifiedPayload, { chunkSize: 2 });
    const text = await chunkedBlob.text();
    const parsed = JSON.parse(text);

    assert.equal(parsed.qaData.length, 5);
    assert.equal(parsed.demiResolution.resolutions.length, 3);
    const verification = await verifyKnowledgeExportResolution(parsed);
    assert.equal(verification.verified, true);
    assert.equal(verification.resolutions.length, 3);
  });

  test('generation updates verified records without being blocked when respectVerified is false', async () => {
    await putKnowledgeRecord({
      id: 'verified-reconcile-id',
      question: 'Câu hỏi verified ban đầu',
      answer: 'Trả lời verified v1.',
      verified: true,
      conflictResolution: 'replace',
    }, { source: 'custom' });

    await putKnowledgeRecords([{
      id: 'verified-reconcile-id',
      question: 'Câu hỏi verified ban đầu',
      answer: 'Trả lời verified v2.',
      verified: true,
      conflictResolution: 'keep_existing',
    }], { source: 'custom', respectVerified: false });

    const cutover = await enableGenerationCutover({ verifyChecksum: true });
    assert.equal(cutover.health.ok, true);
    const [genRecord] = await getKnowledgeRecordsByIds(['verified-reconcile-id'], { source: 'custom' });
    assert.equal(genRecord?.answer, 'Trả lời verified v2.');
  });

  test('learningEngine guards null candidates, isolates review entry IDs with targetId, and merges keywords', () => {
    assert.equal(findNearDuplicateKnowledge('Câu hỏi bất kỳ?', null as unknown as Array<Record<string, unknown>>), null);
    assert.equal(findNearDuplicateKnowledge('Câu hỏi bất kỳ?', undefined), null);

    const existing = {
      id: 'learn-existing-1',
      question: 'Thuật toán sắp xếp nhanh là gì?',
      answer: 'Là quicksort.',
      keywords: ['quicksort', 'chia để trị'],
      source: 'learned',
      createdAt: '2026-01-01T00:00:00.000Z',
    };
    const duplicate = learnFromCommand('Thuật toán sắp xếp nhanh là gì? | Giải thuật chia để trị O(n log n).', [existing]);
    assert.equal(duplicate.ok, true);
    if (!duplicate.ok || !duplicate.reviewRequired) return;
    assert.notEqual(duplicate.entry.id, existing.id);
    assert.equal(duplicate.entry.targetId, existing.id);
    assert.equal(duplicate.entry.status, 'pending_review');
    assert.ok(duplicate.entry.keywords?.includes('quicksort'));
    assert.ok(duplicate.entry.keywords?.includes('thuật'));
  });

  test('modelCatalog keeps skipNextAssistantAfterCommand across invalid items, slices surrogates safely, and caps total reference chars', () => {
    const history = normalizeConversationHistory([
      { role: 'user', content: 'Hỏi hợp lệ 1' },
      { role: 'assistant', content: 'Đáp hợp lệ 1' },
      { role: 'user', content: '/learn A | B' },
      { role: 'system', content: 'Thông báo hệ thống xen giữa' },
      { role: 'assistant', content: 'Đã học câu hỏi mới thành công!' },
    ]);
    assert.deepEqual(history, [
      { role: 'user', content: 'Hỏi hợp lệ 1' },
      { role: 'assistant', content: 'Đáp hợp lệ 1' },
    ]);

    const emojiText = '😀'.repeat(20);
    const slicedHistory = normalizeConversationHistory(
      [
        { role: 'user', content: emojiText },
        { role: 'assistant', content: emojiText },
      ],
      { maxItemChars: 5, maxChars: 10 },
    );
    assert.equal(slicedHistory.length, 2);
    assert.equal(slicedHistory[0].content.isWellFormed(), true);
    assert.equal(slicedHistory[1].content.isWellFormed(), true);

    const turns = buildAlternatingChatMessages(
      {
        prompt: 'Tổng hợp lại',
        context: [
          { title: 'Nguồn A', content: 'A'.repeat(700) },
          { title: 'Nguồn B', content: 'B'.repeat(700) },
          { title: 'Nguồn C', content: 'C'.repeat(700) },
        ],
      },
      { maxContextItems: 3, maxContextChars: 1000 },
    );
    const systemAndPrompt = turns[0].content;
    const referenceBlock = systemAndPrompt.match(/<reference_data>\n([\s\S]*)\n<\/reference_data>/)?.[1] || '';
    assert.ok(referenceBlock.includes('A'.repeat(700)));
    assert.ok(referenceBlock.includes('B'.repeat(300)));
    assert.equal(referenceBlock.includes('B'.repeat(301)), false);
    assert.equal(referenceBlock.includes('Nguồn 3'), false);
  });

  test('chatbotEngine avoids score 1 on generic keywords and offline/pretrained math handle edge inputs', () => {
    const learnedStyleEntry = {
      id: 'token-def',
      question: 'What is a token?',
      keywords: ['what', 'is', 'a', 'token'],
      answer: 'A unit of text.',
      status: 'approved',
    };
    assert.equal(findBestAnswer('what', [learnedStyleEntry]).status, 'unknown');
    assert.equal(findBestAnswer('is', [learnedStyleEntry]).status, 'unknown');
    assert.equal(findBestAnswer('What is a token?', [learnedStyleEntry]).score, 1);

    assert.throws(() => cosineSimilarity(new Float32Array(0), new Float32Array(0)), /không được rỗng/);
    assert.equal(getOfflineVectorKeys('Ngôn ngữ lập trình TypeScript', 4, 256).length, 4);

    const tiny = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
    tiny[0] = 1e-30;
    tiny[1] = 2e-30;
    const quantizedTiny = quantizePretrainedEmbedding(tiny);
    assert.ok(quantizedTiny instanceof Int8Array);

    assert.throws(() => selectTopVectorKeys(new Float32Array(16), 0), /Số khóa/);
    const bigVec = new Float32Array(4096);
    bigVec[10] = 0.5;
    bigVec[2000] = -0.9;
    bigVec[4095] = 0.7;
    assert.deepEqual(selectTopVectorKeys(bigVec, 2), ['2000:-', '4095:+']);
  });

  test('textNormalization guards __proto__, aligns surrogate slices, and detects changes anywhere in large packs', () => {
    const untrusted = JSON.parse('{"a":1,"__proto__":{"polluted":true}}');
    const safe = canonicalizeValue(untrusted) as object;
    assert.equal(Object.hasOwn(safe, '__proto__'), false);
    assert.equal(({} as Record<string, TestStorageValue>).polluted, undefined);

    const emojiPair = 'Hi😀!';
    assert.equal(getSurrogateSafeSliceIndex(emojiPair, 3), 4);
    assert.equal(emojiPair.slice(0, getSurrogateSafeSliceIndex(emojiPair, 3)), 'Hi😀');

    const createPack = (changedAnswer: string) => ({
      version: 2,
      qaData: Array.from({ length: 120 }, (_, i) => ({
        id: `q-${i}`,
        question: `Q${i}`,
        answer: i === 57 ? changedAnswer : `A${i}`,
      })),
      suggestedQuestions: [],
    });
    const original = createPack('A57');
    const changed = createPack('edited answer');
    const signature = createKnowledgeSignature(original);
    assert.notEqual(signature, createKnowledgeSignature(changed));
    assert.equal(signature, createKnowledgeSignature(createPack('A57')));
    assert.match(signature, /^[a-f0-9]{32}:[a-z0-9]+$/);
  });

  test('slices emojis cleanly across keywords, citations, and shared-reference JSON blobs', async () => {
    const emojiHead = '🎉'.repeat(160);
    const [kw] = normalizeRecordKeywords([`${emojiHead}tail`], { truncateLong: true, maxLength: 65 as unknown as 120 });
    assert.equal(kw.isWellFormed(), true);
    assert.ok(kw.length <= 65);

    const safePrefix = sliceTextHeadSafe(`${'🚀'.repeat(200)}end`, 320);
    assert.equal(safePrefix.isWellFormed(), true);
    assert.ok(safePrefix.length <= 320);

    const citations = buildMessageCitations(
      null,
      [{
        id: 'cite-emoji',
        question: 'Emoji test?',
        answer: `${'🚀'.repeat(200)}end`,
        source: 'learned',
        vectorKeys: [],
        score: 0.91,
      }],
      'Emoji test?',
    );
    assert.equal(citations[0]?.answer?.isWellFormed(), true);
    assert.ok((citations[0]?.answer?.length ?? 0) <= 320);

    const sharedItems = Array.from({ length: 15 }, (_, idx) => ({ id: idx, label: '🚀' }));
    const dagPayload = { branchA: sharedItems, branchB: sharedItems };
    const dagBlob = await serializeJsonBlobAsync(dagPayload, { chunkSize: 5 });
    const parsedDag = JSON.parse(await dagBlob.text());
    assert.equal(parsedDag.branchA.length, 15);
    assert.equal(parsedDag.branchB.length, 15);
  });

  test('createKnowledgeController locks concurrent export confirmation and resets cleanly on download failure', async () => {
    await withMockExportDownload(async ({ getLastJson }) => {
      let pending: ReviewStateRecord | null = null as ReviewStateRecord | null;
      const replies: string[] = [];
      const controller = createTestKnowledgeController({
        knowledgeData: {
          ...demiKnowledgeData,
          qaData: [
            {
              id: 'clean-export-1',
              keywords: ['biển báo dừng lại'],
              answer: 'Phải dừng xe trước vạch dừng.',
            },
          ],
        },
        baseDataSignature: 'export-lock-sig',
        setPendingExportConfirm: (next) => { pending = next as ReviewStateRecord | null; },
        appendBotReply: (msg: string) => { replies.push(msg); },
      });

      await controller.exportKnowledge();
      assert.ok(pending?.verifiedData);

      const originalCreateObjectURL = URL.createObjectURL;
      URL.createObjectURL = (() => {
        throw new Error('Blob URL thất bại');
      }) as typeof URL.createObjectURL;

      // First attempt fails during Blob URL creation -> must catch cleanly & clear lock
      const failed = await controller.confirmPendingExportDownload(pending as unknown as Parameters<typeof controller.confirmPendingExportDownload>[0]);
      assert.equal(failed, false);
      assert.match(replies[0] || '', /Không xuất được dữ liệu: Blob URL thất bại/);

      // Second attempt proceeds after failure reset
      URL.createObjectURL = originalCreateObjectURL;
      const succeeded = await controller.confirmPendingExportDownload(pending as unknown as Parameters<typeof controller.confirmPendingExportDownload>[0]);
      assert.equal(succeeded, true);
      assert.ok(getLastJson().includes('clean-export-1'));
    });
  });

  test('createKnowledgeSearchClient rejects empty ArrayBuffer packs and buildKnowledgePack validates oversized IDs', async () => {
    const client = createKnowledgeSearchClient();
    await assert.rejects(
      client.installPack(
        { id: 'pack-empty', name: 'Empty', version: '1.0.0', recordCount: 1 },
        { size: 0, arrayBuffer: async () => new ArrayBuffer(0) } as unknown as File,
      ),
      /rỗng hoặc không hợp lệ/i,
    );
    client.dispose();

    const oversizedId = 'x'.repeat(200);
    assert.throws(
      () => validatePackRecords([{ id: oversizedId, question: 'Q?', answer: 'A' }], 'pack-id-test'),
      /ID bản ghi .*quá dài/i,
    );
  });

});

// ---- WASM parity tests (merged from wasm-parity.test.ts) ----

const projectRoot = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const wasmBinaryPath = path.join(projectRoot, 'public', 'wasm', 'demi_wasm_bg.wasm');
const wasmPackageAvailable = existsSync(wasmBinaryPath);
const wasmBytes = wasmPackageAvailable ? readFileSync(wasmBinaryPath) : null;
const wasmSkipReason = wasmPackageAvailable
  ? false
  : 'demi_wasm package is not built (public/wasm is absent)';

interface DemiWasmParityModule {
  default: (options?: { module_or_path?: unknown }) => Promise<unknown>;
  are_questions_equivalent: (left?: string | null, right?: string | null) => boolean;
  calculate_character_similarity: (left: string, right: string, size: number) => number;
  calculate_levenshtein: (left: string, right: string) => number;
  calculate_similarity: (left: string, right: string) => number;
  compute_text_diff: (beforeText: string, afterText: string) => string;
  cosine_quantized_embedding: (left: Int8Array | number[], right: Float32Array | number[]) => number;
  cosine_similarity: (left: Float32Array | number[], right: Float32Array | number[]) => number;
  embed_text_offline: (input: string, dimensions: number) => Float32Array;
  extract_character_ngrams: (input: string, size: number) => string;
  extract_keywords: (input: string) => string[];
  find_best_answer: (question: string, entriesJson: string, highThreshold: number, mediumThreshold: number) => string;
  find_near_duplicate_knowledge: (question: string, candidatesJson: string, excludeId: string | null | undefined, threshold: number) => string;
  get_offline_vector_keys: (input: string, count: number) => string;
  learn_from_command: (payload: string, existingJson: string, newIdReview: string, newIdFresh: string, now: string) => string;
  normalize_record_keywords: (keywordSourcesJson: string, fallbackText: string, maxItems: number, maxLength: number, truncateLong: boolean) => string;
  normalize_search_text: (input: string) => string;
  normalize_text: (input: string) => string;
  parse_learn_command: (payload: string) => string;
  pretrained_embedding_keys: (vector: Float32Array | number[], count: number) => string;
  quantize_pretrained_embedding: (vector: Float32Array | number[]) => Int8Array;
  select_top_vector_keys: (vector: Float32Array | number[], count: number) => string;
}

const demiWasmSpecifier = '../public/wasm/demi_wasm.js';
let wasm: DemiWasmParityModule | null = null;

before(async () => {
  if (!wasmBytes) return;
  const wasmPackage = (await import(/* @vite-ignore */ demiWasmSpecifier)) as DemiWasmParityModule;
  await wasmPackage.default({ module_or_path: wasmBytes });
  wasm = wasmPackage;
});

const TEXT_CORPUS = [
  'Xin chào Demi',
  '  JavaScript   là   ngôn ngữ lập trình!  ',
  'Unicode: Ä Ö Ü ß —  — العربية',
  'Café naïve résumé',
  '!!! ??? ...',
  'a'.repeat(300),
  'Mix ế ề ệ Tiếng Việt đầy đủ dấu',
  '',
  '   ',
  'Emoji 🚀🎉 test 😊',
];

test('normalize_text parity', { skip: wasmSkipReason }, () => {
  for (const input of TEXT_CORPUS) {
    assert.equal(wasm!.normalize_text(input), normalizeText(input), `normalizeText(${JSON.stringify(input)})`);
  }
});

test('normalize_search_text parity', { skip: wasmSkipReason }, () => {
  for (const input of TEXT_CORPUS) {
    assert.equal(wasm!.normalize_search_text(input), normalizeSearchText(input), `normalizeSearchText(${JSON.stringify(input)})`);
  }
});

test('extract_keywords parity', { skip: wasmSkipReason }, () => {
  for (const input of TEXT_CORPUS) {
    assert.deepEqual(wasm!.extract_keywords(input), extractKeywords(input), `extractKeywords(${JSON.stringify(input)})`);
  }
});

test('normalize_record_keywords parity', { skip: wasmSkipReason }, () => {
  const cases: Array<[unknown[], Record<string, unknown>]> = [
    [['JavaScript', 'javascript', '  JS  '], { fallbackText: 'fallback question here' }],
    [[], { fallbackText: 'Câu hỏi dài với nhiều từ khóa khác nhau' }],
    [[1, null, 'valid', ''], { fallbackText: '' }],
    [['x'.repeat(200)], { fallbackText: '', truncateLong: true, maxLength: 120 }],
    [['a', 'b', 'c'], { fallbackText: '', maxItems: 2 }],
    [[], { fallbackText: '!!!' }],
  ];
  for (const [sources, options] of cases) {
    const expected = normalizeRecordKeywords(sources, options);
    const actual = JSON.parse(wasm!.normalize_record_keywords(
      JSON.stringify(sources),
      String(options.fallbackText ?? ''),
      Number(options.maxItems ?? 30),
      Number(options.maxLength ?? 120),
      Boolean(options.truncateLong),
    ));
    assert.deepEqual(actual, expected, `normalizeRecordKeywords(${JSON.stringify(sources)})`);
  }
});

test('are_questions_equivalent parity', { skip: wasmSkipReason }, () => {
  const pairs = [
    ['Xin chào!', 'xin chào'],
    ['!!!', '???'],
    ['   ', ''],
    ['Rust là gì?', 'rust la gi'],
    [null, ''],
    ['abc', null],
  ];
  for (const [left, right] of pairs) {
    assert.equal(
      wasm!.are_questions_equivalent(left, right),
      areQuestionsEquivalent(left, right),
      `areQuestionsEquivalent(${JSON.stringify([left, right])})`,
    );
  }
});

test('compute_text_diff parity', { skip: wasmSkipReason }, () => {
  const pairs = [
    ['hello world', 'hello there world'],
    ['same text', 'same text'],
    ['', 'new content'],
    ['old content', ''],
    ['dòng một\ndòng hai', 'dòng một đã sửa\ndòng hai'],
    ['a  b   c', 'a b c'],
  ];
  for (const [before, after] of pairs) {
    assert.deepEqual(
      JSON.parse(wasm!.compute_text_diff(before, after)),
      computeTextDiff(before, after),
      `computeTextDiff(${JSON.stringify([before, after])})`,
    );
  }
});

test('calculate_levenshtein parity', { skip: wasmSkipReason }, () => {
  const pairs = [
    ['kitten', 'sitting'],
    ['Xin chào', 'xin chào'],
    ['ế', 'e'],
    ['', 'abc'],
    ['abc', ''],
    ['😀😃😄', '😀😁😃'],
  ];
  for (const [left, right] of pairs) {
    assert.equal(wasm!.calculate_levenshtein(left, right), calculateLevenshtein(left, right));
  }
});

test('calculate_similarity parity', { skip: wasmSkipReason }, () => {
  const pairs = [
    ['JavaScript là gì?', 'javascript là gì'],
    ['lập trình', 'thời tiết hôm nay'],
    ['Rust là ngôn ngữ hệ thống', 'Rust hệ thống'],
    ['', ''],
    ['a', 'b'],
    ['Cách học ngoại ngữ hiệu quả', 'phương pháp học tiếng anh nhanh'],
  ];
  for (const [left, right] of pairs) {
    const expected = calculateSimilarity(left, right);
    const actual = wasm!.calculate_similarity(left, right);
    assert.ok(
      Math.abs(actual - expected) < 1e-12,
      `calculateSimilarity(${JSON.stringify([left, right])}): wasm=${actual} js=${expected}`,
    );
  }
});

test('calculate_character_similarity parity', { skip: wasmSkipReason }, () => {
  for (const size of [1, 3, 5]) {
    const expected = calculateCharacterSimilarity('hello world', 'hello there', size);
    const actual = wasm!.calculate_character_similarity('hello world', 'hello there', size);
    assert.ok(Math.abs(actual - expected) < 1e-12);
  }
});

test('extract_character_ngrams parity', { skip: wasmSkipReason }, () => {
  assert.deepEqual(
    JSON.parse(wasm!.extract_character_ngrams('hello world', 3)),
    extractCharacterNgrams('hello world', 3),
  );
});

const QA_ENTRIES = [
  { id: 'js', question: 'JavaScript là gì?', answer: 'Ngôn ngữ lập trình web.', keywords: ['javascript', 'web'], status: 'approved', source: 'bundled' },
  { id: 'rust', question: 'Rust là gì?', answer: 'Ngôn ngữ hệ thống an toàn.', keywords: ['rust', 'hệ thống'], status: 'approved', source: 'learned' },
  { id: 'pending', question: 'Python là gì?', answer: 'Ngôn ngữ đa dụng.', status: 'pending_review', source: 'learned' },
  { id: 'rs2', question: 'Rust dùng để làm gì?', answer: 'Hệ thống hiệu năng cao.', keywords: ['rust', 'performance'], status: 'approved', source: 'custom' },
];

test('find_best_answer parity', { skip: wasmSkipReason }, () => {
  const queries = [
    'JavaScript là gì?',
    'rust là gì',
    'Rust dùng để làm gì?',
    'Python là gì?',
    'thời tiết hôm nay thế nào',
    'cách học ngoại ngữ',
  ];
  for (const query of queries) {
    const expected = findBestAnswer(query, QA_ENTRIES);
    const raw = JSON.parse(wasm!.find_best_answer(query, JSON.stringify(QA_ENTRIES), 0.62, 0.38));
    const actual = {
      ...raw,
      entry: Number.isSafeInteger(raw.entryIndex) ? QA_ENTRIES[raw.entryIndex] : undefined,
    };
    delete actual.entryIndex;
    const expectedClean = { ...expected };
    delete expectedClean.entry;
    assert.equal(actual.status, expected.status, `status for ${query}`);
    assert.equal(actual.answer, expected.answer, `answer for ${query}`);
    assert.equal(actual.score, expected.score, `score for ${query}`);
    assert.deepEqual(actual.entry, expected.entry, `entry for ${query}`);
  }
});

test('embed_text_offline parity', { skip: wasmSkipReason }, () => {
  for (const input of ['Xin chào Demi', 'JavaScript là gì?', 'lập trình hệ thống', '']) {
    const expected = embedTextOffline(input, OFFLINE_EMBEDDING_DIMENSIONS);
    const actual = wasm!.embed_text_offline(input, OFFLINE_EMBEDDING_DIMENSIONS);
    assert.ok(actual instanceof Float32Array);
    assert.equal(actual.length, expected.length);
    for (let i = 0; i < expected.length; i += 1) {
      assert.equal(actual[i], expected[i], `embed[${i}] for ${JSON.stringify(input)}`);
    }
  }
});

test('cosine_similarity parity', { skip: wasmSkipReason }, () => {
  const pairs: Array<[Float32Array, Float32Array]> = [
    [embedTextOffline('hello world', 64), embedTextOffline('hello there', 64)],
    [Float32Array.of(2, 0), Float32Array.of(10, 10)],
  ];
  for (const [left, right] of pairs) {
    assert.equal(wasm!.cosine_similarity(left, right), cosineSimilarity(left, right));
  }
});

test('select_top_vector_keys parity', { skip: wasmSkipReason }, () => {
  const vector = embedTextOffline('vector test input', 128);
  for (const count of [1, 6, 20]) {
    assert.deepEqual(
      JSON.parse(wasm!.select_top_vector_keys(vector, count)),
      selectTopVectorKeys(vector, count),
    );
  }
});

test('get_offline_vector_keys parity', { skip: wasmSkipReason }, () => {
  assert.deepEqual(
    JSON.parse(wasm!.get_offline_vector_keys('offline keys test', 6)),
    getOfflineVectorKeys('offline keys test', 6),
  );
});

function makePretrainedVector(seed: number): Float32Array {
  const vector = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  let state = seed >>> 0;
  for (let i = 0; i < vector.length; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    vector[i] = ((state / 0xffffffff) * 2 - 1) * 0.1;
  }
  return vector;
}

test('quantize_pretrained_embedding parity', { skip: wasmSkipReason }, () => {
  const vector = makePretrainedVector(42);
  const expected = quantizePretrainedEmbedding(vector);
  const actual = wasm!.quantize_pretrained_embedding(vector);
  assert.ok(actual instanceof Int8Array);
  assert.deepEqual([...actual], [...expected]);
});

test('pretrained_embedding_keys parity', { skip: wasmSkipReason }, () => {
  const vector = makePretrainedVector(7);
  assert.deepEqual(
    JSON.parse(wasm!.pretrained_embedding_keys(vector, 8)),
    pretrainedEmbeddingKeys(vector, 8),
  );
});

test('cosine_quantized_embedding parity', { skip: wasmSkipReason }, () => {
  const stored = quantizePretrainedEmbedding(makePretrainedVector(11));
  const query = makePretrainedVector(12);
  assert.equal(
    wasm!.cosine_quantized_embedding(stored, query),
    cosineQuantizedEmbedding(stored, query),
  );
});

const LEARN_EXISTING: Array<Record<string, unknown>> = [
  { id: 'k1', question: 'JavaScript là gì?', answer: 'Ngôn ngữ lập trình web.', keywords: ['javascript'], source: 'learned', createdAt: '2025-01-01T00:00:00.000Z' },
  { id: 'k2', question: 'Hoàn toàn khác', answer: 'Không liên quan.', keywords: ['khac'], source: 'custom' },
];

test('parse_learn_command parity', { skip: wasmSkipReason }, () => {
  for (const payload of ['/learn Rust là gì? | Rust là ngôn ngữ hệ thống.', 'no pipe', '/learn | empty question']) {
    assert.deepEqual(
      JSON.parse(wasm!.parse_learn_command(payload)),
      parseLearnCommandPayload(payload),
    );
  }
});

test('find_near_duplicate_knowledge parity', { skip: wasmSkipReason }, () => {
  const matched = JSON.parse(wasm!.find_near_duplicate_knowledge(
    'JavaScript là gì?',
    JSON.stringify(LEARN_EXISTING),
    null,
    0.58,
  ));
  const expected = findNearDuplicateKnowledge('JavaScript là gì?', LEARN_EXISTING);
  if (expected === null) {
    assert.equal(matched, null);
  } else {
    assert.equal(matched.index, LEARN_EXISTING.indexOf(expected.item));
    assert.ok(Math.abs(matched.similarity - expected.similarity) < 1e-12);
  }
  assert.equal(
    JSON.parse(wasm!.find_near_duplicate_knowledge('xyz không liên quan', JSON.stringify(LEARN_EXISTING), null, 0.58)),
    null,
  );
});

test('learn_from_command parity (ignoring generated ids/timestamps)', { skip: wasmSkipReason }, () => {
  const stripEntry = (entry: Record<string, unknown> | undefined) => {
    if (!entry) return entry;
    const { id, createdAt, updatedAt, ...rest } = entry;
    return rest;
  };
  for (const payload of [
    'Rust là gì? | Rust là ngôn ngữ lập trình hệ thống.',
    'JavaScript là gì? | Câu trả lời mới hoàn toàn.',
    'invalid payload',
  ]) {
    const jsResult = learnFromCommand(payload, LEARN_EXISTING);
    const wasmResult = JSON.parse(wasm!.learn_from_command(
      payload,
      JSON.stringify(LEARN_EXISTING),
      'learn_review_fixed',
      'learn_fixed',
      '2026-01-01T00:00:00.000Z',
    ));
    assert.equal(wasmResult.ok, jsResult.ok, `ok for ${payload}`);
    if (!wasmResult.ok) {
      assert.equal((wasmResult as { error?: unknown }).error, (jsResult as { error?: unknown }).error);
      continue;
    }
    assert.equal(wasmResult.reviewRequired, jsResult.reviewRequired);
    assert.equal(wasmResult.updated, jsResult.updated);
    assert.deepEqual(stripEntry(wasmResult.entry), stripEntry(jsResult.entry));
    if (wasmResult.reviewRequired) {
      assert.ok(Math.abs(wasmResult.similarity - jsResult.similarity) < 1e-12);
      assert.equal(LEARN_EXISTING[wasmResult.duplicateIndex]?.id, jsResult.duplicate?.id);
    }
  }
});


test('deleteKnowledgeDatabase purges Rust HNSW snapshots and keeps SQLite reusable', async () => {
  const cacheKey = 'sqlite:purge-cache-regression';
  let disposed = false;
  const index: DemiHnswIndexHandle = {
    free: () => { disposed = true; },
    size: 1,
    memory_usage_bytes: 0,
    add: () => {},
    remove: () => true,
    search_keys: () => new Uint32Array(),
  };
  pretrainedHnswIndexCache.set(cacheKey, {
    index,
    keyToRecord: new Map(),
    generationId: 'purge-cache-regression',
  });

  try {
    await deleteKnowledgeDatabase();
    assert.equal(disposed, true);
    assert.equal(pretrainedHnswIndexCache.has(cacheKey), false);
    await setKnowledgeMetadata('purge-reopen-probe', { ready: true });
    assert.deepEqual(await getKnowledgeMetadata('purge-reopen-probe'), { ready: true });
  } finally {
    await deleteKnowledgeDatabase();
  }
});

describe('FlatKnowledgeIndexBuffer (DEMF v2) RAM index', () => {
  beforeEach(async () => {
    await deleteKnowledgeDatabase();
  });

  afterEach(async () => {
    await deleteKnowledgeDatabase();
  });

  test('embedTextOfflineInto writes exact bit-for-bit L2-normalized vectors into a matrix slice', () => {
    const sample = 'Hướng dẫn lập trình TypeScript strict và SQLite WASM';
    const expected = embedTextOffline(sample, OFFLINE_EMBEDDING_DIMENSIONS);
    const matrix = new Float32Array(OFFLINE_EMBEDDING_DIMENSIONS * 3);
    embedTextOfflineInto(sample, matrix, OFFLINE_EMBEDDING_DIMENSIONS, OFFLINE_EMBEDDING_DIMENSIONS);
    for (let i = 0; i < OFFLINE_EMBEDDING_DIMENSIONS; i += 1) {
      assert.equal(matrix[OFFLINE_EMBEDDING_DIMENSIONS + i], expected[i]);
    }
  });

  test('maintains metaTable (Uint32Array), power-of-2 utf8Blob (Uint8Array), and vectorMatrix (Float32Array)', () => {
    const index = new FlatKnowledgeIndexBuffer({
      initialSlotCapacity: 16,
      initialBlobCapacity: 256,
    });
    assert.equal(index.magic, DEMF_MAGIC);
    assert.equal(index.version, DEMF_VERSION);
    assert.ok(index.metaTable instanceof Uint32Array);
    assert.ok(index.utf8Blob instanceof Uint8Array);
    assert.ok(index.vectorMatrix instanceof Float32Array);
    assert.equal(index.utf8Blob.byteLength, 256);

    for (let i = 0; i < 40; i += 1) {
      index.upsertRecord({
        id: `demf-growth-${i}`,
        source: 'learned',
        question: `Câu hỏi tiếng Việt có dấu số ${i} về thuật toán tìm kiếm vector`,
        answer: `Câu trả lời chi tiết số ${i} sử dụng TypedArray trong RAM để tối ưu tốc độ`,
        keywords: ['typedarray', 'utf8', `mục_${i}`],
        categoryId: 'tech',
        status: 'approved',
      });
    }

    const stats = index.getMemoryStats();
    assert.equal(stats.format, 'DEMF');
    assert.equal(stats.version, 2);
    assert.equal(stats.activeRecords, 40);
    assert.equal(stats.slotCapacity, 64);
    assert.ok(stats.utf8BlobBytes > 256);
    // Power-of-2 capacity invariants for utf8Blob and slotCapacity
    assert.equal(stats.utf8BlobBytes & (stats.utf8BlobBytes - 1), 0);
    assert.equal(stats.slotCapacity & (stats.slotCapacity - 1), 0);
  });

  test('hydrates sequentially via SQLite cursor, searches Top-K by cosine, and updates incrementally on /learn, edit, and delete', async () => {
    await putKnowledgeRecords([
      {
        id: 'b-sql',
        question: 'SQLite WASM lưu trữ thế nào?',
        answer: 'Dùng opfs-sahpool và fallback :memory:.',
        keywords: ['sqlite', 'opfs'],
        categoryId: 'storage',
        status: 'approved',
      },
      {
        id: 'b-pending',
        question: 'SQLite bản nháp chưa duyệt',
        answer: 'Không nên trả lời khi đang chờ duyệt.',
        status: 'pending_review',
      },
      {
        id: 'b-weather',
        question: 'Thời tiết Hà Nội hôm nay',
        answer: 'Trời nắng nhẹ, gió đông nam.',
        keywords: ['thời tiết'],
        categoryId: 'weather',
        status: 'approved',
      },
    ], { source: 'bundled' });

    await putKnowledgeRecord({
      id: 'l-ts',
      question: 'TypeScript strict có lợi ích gì?',
      answer: 'Phát hiện lỗi kiểu tĩnh ngay lúc biên dịch.',
      keywords: ['typescript', 'strict'],
      categoryId: 'programming',
    }, { source: 'learned' });

    const db = await initSqliteKnowledgeDb();
    assert.ok(db);
    const generationId = sqliteActiveGenerationId(db!);
    assert.ok(generationId);

    const flatIndex = new FlatKnowledgeIndexBuffer();
    const loadedCount = flatIndex.loadFromSqlite(db!, generationId!);
    assert.equal(loadedCount, 4);
    assert.equal(flatIndex.generationId, generationId);

    const topStorage = flatIndex.searchTopK('opfs-sahpool SQLite lưu trữ', { limit: 2, minScore: -1 });
    assert.equal(topStorage.length, 2);
    assert.equal(topStorage[0].record.id, 'b-sql');
    assert.equal(topStorage[0].record.source, 'bundled');
    assert.equal(topStorage.some((m) => m.record.id === 'b-pending'), false);

    // Filter by source
    const learnedOnly = flatIndex.searchTopK('TypeScript strict', { source: 'learned', limit: 5, minScore: -1 });
    assert.equal(learnedOnly.length, 1);
    assert.equal(learnedOnly[0].record.id, 'l-ts');

    // Instant /learn upsert
    flatIndex.upsertRecord({
      id: 'l-demf',
      source: 'learned',
      question: 'DEMF v2 là gì?',
      answer: 'Định dạng bộ đệm phẳng metaTable, utf8Blob và vectorMatrix trên RAM.',
      keywords: ['demf', 'cosine'],
      categoryId: 'architecture',
      status: 'approved',
    });
    assert.equal(flatIndex.count, 5);
    const demfHit = flatIndex.searchTopK('DEMF v2 metaTable vectorMatrix', { limit: 1, minScore: -1 });
    assert.equal(demfHit.length, 1);
    assert.equal(demfHit[0].record.id, 'l-demf');
    assert.match(demfHit[0].record.answer, /Định dạng bộ đệm phẳng/);

    // Instant edit of existing record
    flatIndex.upsertRecord({
      id: 'l-demf',
      source: 'learned',
      question: 'DEMF v2 là gì?',
      answer: 'Phiên bản cập nhật giải mã Top-K trong vài mili-giây.',
      keywords: ['demf', 'topk'],
      categoryId: 'architecture',
      status: 'approved',
    });
    assert.equal(flatIndex.count, 5);
    const editedHit = flatIndex.searchTopK('DEMF v2 Top-K', { limit: 1, minScore: -1 });
    assert.equal(editedHit[0].record.answer, 'Phiên bản cập nhật giải mã Top-K trong vài mili-giây.');

    // Instant delete + slot reuse
    assert.equal(flatIndex.deleteRecord('learned', 'l-demf'), true);
    assert.equal(flatIndex.deleteRecord('learned', 'l-demf'), false);
    assert.equal(flatIndex.count, 4);
    assert.equal(flatIndex.hasRecord('learned', 'l-demf'), false);

    const afterDelete = flatIndex.searchTopK('DEMF v2 Top-K', { source: 'learned', limit: 5, minScore: -1 });
    assert.equal(afterDelete.some((m) => m.record.id === 'l-demf'), false);

    // Reusing freed slot without increasing slotCount
    const slotsBeforeReuse = flatIndex.slotCount;
    flatIndex.upsertRecord({
      id: 'l-reuse',
      source: 'learned',
      question: 'Tái sử dụng slot bộ nhớ',
      answer: 'Giữ slotCount ổn định khi thêm sau khi xóa.',
      status: 'approved',
    });
    assert.equal(flatIndex.slotCount, slotsBeforeReuse);
    assert.equal(flatIndex.count, 5);
  });

  test('compacts utf8Blob when repeated edits/deletes create >50% dead UTF-8 bytes', () => {
    const index = new FlatKnowledgeIndexBuffer({ initialSlotCapacity: 16, initialBlobCapacity: 1024 });
    const bigText = 'Nội dung kiến thức dài để kiểm tra thu gọn utf8Blob '.repeat(40);
    for (let i = 0; i < 30; i += 1) {
      index.upsertRecord({
        id: `compact-${i}`,
        source: 'learned',
        question: `Câu hỏi ${i}`,
        answer: bigText,
        status: 'approved',
      });
    }
    const peakBlobBytes = index.utf8UsedBytes;
    assert.ok(peakBlobBytes > 65_536);

    for (let i = 0; i < 25; i += 1) {
      index.deleteRecord('learned', `compact-${i}`);
    }
    assert.ok(index.utf8UsedBytes < peakBlobBytes);
    assert.equal(index.count, 5);
    const hit = index.searchTopK('Câu hỏi 29', { limit: 5, minScore: -1 });
    assert.equal(hit.some((m) => m.record.id === 'compact-29'), true);
  });

  test('compacts dead slots (>50% tombstones), reclaims memory at zero count, and guards L2 query edge scales', () => {
    const index = new FlatKnowledgeIndexBuffer({ initialSlotCapacity: 16, initialBlobCapacity: 256 });
    for (let i = 0; i < 1200; i += 1) {
      index.upsertRecord({
        id: `bulk-${i}`,
        source: 'learned',
        question: `Kiến thức về chủ đề số ${i}`,
        answer: `Nội dung chi tiết của chủ đề ${i}`,
        status: 'approved',
      });
    }
    assert.equal(index.slotCapacity, 2048);

    // Deleting 1,100 records from 1,200 hits the 1,024-tombstone threshold on delete #1024
    // (compacting 1,200 -> 176 slots / 256 cap), leaving 100 active out of 176 slots.
    for (let i = 0; i < 1100; i += 1) {
      index.deleteRecord('learned', `bulk-${i}`);
    }
    assert.equal(index.count, 100);
    assert.equal(index.slotCount, 176);
    assert.equal(index.slotCapacity, 256);

    // Explicit compact() reclaims the remaining 76 tombstones too
    index.compact();
    assert.equal(index.slotCount, 100);
    assert.equal(index.slotCapacity, 128);

    // Scale-extreme query vectors (near underflow / large magnitude) and zero vector must never produce NaN
    const targetVec = embedTextOffline(
      'Kiến thức về chủ đề số 1150\nNội dung chi tiết của chủ đề 1150',
      OFFLINE_EMBEDDING_DIMENSIONS,
    );
    const tinyVec = new Float32Array(targetVec.map((v) => v * 1e-25));
    const hugeVec = new Float32Array(targetVec.map((v) => v * 1e25));
    const zeroVec = new Float32Array(OFFLINE_EMBEDDING_DIMENSIONS);

    const tinyHit = index.searchTopK(tinyVec, { limit: 1, minScore: 0.99 });
    const hugeHit = index.searchTopK(hugeVec, { limit: 1, minScore: 0.99 });
    assert.equal(tinyHit[0]?.record.id, 'bulk-1150');
    assert.ok(Number.isFinite(tinyHit[0]?.score) && (tinyHit[0]?.score ?? 0) > 0.99);
    assert.equal(hugeHit[0]?.record.id, 'bulk-1150');
    assert.ok(Number.isFinite(hugeHit[0]?.score) && (hugeHit[0]?.score ?? 0) > 0.99);
    assert.deepEqual(index.searchTopK(zeroVec, { limit: 5, minScore: -1 }), []);

    // Deleting all remaining records reclaims buffers back to initial capacities
    for (let i = 1100; i < 1200; i += 1) {
      index.deleteRecord('learned', `bulk-${i}`);
    }
    assert.equal(index.count, 0);
    assert.equal(index.slotCount, 0);
    assert.equal(index.slotCapacity, 16);
    assert.equal(index.utf8Blob.byteLength, 256);
  });
});

describe('Hybrid Search, Global BM25, 3-Tier Accuracy, and Conversational Expansion (Mốc 2-5)', () => {
  test('1. preserves Vietnamese document identifiers in tokenizer and clamps vector scores safely in [0, 1]', () => {
    assert.deepEqual(
      tokenizeDemfText('Theo Điều 15 Nghị định 12/2024/NĐ-CP và mẫu ABC-123, thông tư 05.2023/TT-BTC.'),
      ['theo', 'điều', '15', 'nghị', 'định', '12/2024/nđ-cp', 'và', 'mẫu', 'abc-123', 'thông', 'tư', '05.2023/tt-btc'],
    );
    const idents = extractDocumentIdentifiers('Nghị định 12/2024/NĐ-CP Điều 15 mẫu ABC-123');
    assert.ok(idents.includes('12/2024/nđ-cp'));
    assert.ok(idents.includes('12/2024/nd-cp'));
    assert.ok(idents.includes('điều 15'));
    assert.ok(idents.includes('dieu 15'));
    assert.ok(idents.includes('abc-123'));
    assert.equal(foldVietnameseText('Điều 15 NĐ-CP'), 'dieu 15 nd-cp');

    const index = new FlatKnowledgeIndexBuffer();
    index.upsertRecord({
      id: 'vec-1',
      source: 'learned',
      question: 'Nghị định 12/2024/NĐ-CP',
      answer: 'Quy định chi tiết mức phạt hành chính.',
      status: 'approved',
    });

    const negVec = embedTextOffline('Nghị định 12/2024/NĐ-CP', OFFLINE_EMBEDDING_DIMENSIONS).map((x) => -x);
    const negHits = index.searchTopK(negVec, { limit: 1, minScore: -1 });
    assert.equal(negHits.length, 1);
    assert.ok(Number.isFinite(negHits[0].score));
    assert.ok(negHits[0].score >= 0 && negHits[0].score <= 1);
  });

  test('2. maintains global BM25 corpus stats (tokenCount, totalTokens, dfMap, avgDocLen) across upsert, delete, and compact', () => {
    const index = new FlatKnowledgeIndexBuffer({ initialSlotCapacity: 16, initialBlobCapacity: 512 });
    const s0 = index.upsertRecord({
      id: 'bm-short',
      source: 'learned',
      question: 'Thuế đặc thù ZQX-900',
      answer: 'Áp dụng mức thuế ZQX-900 ưu đãi.',
      status: 'approved',
    });
    const s1 = index.upsertRecord({
      id: 'bm-long',
      source: 'learned',
      question: 'Thuế phổ thông',
      answer: 'Quy định chung về thuế '.repeat(25) + 'ZQX-900',
      status: 'approved',
    });
    for (let i = 0; i < 8; i += 1) {
      index.upsertRecord({
        id: `bm-common-${i}`,
        source: 'learned',
        question: `Hướng dẫn thuế số ${i}`,
        answer: 'Nội dung tham khảo về thuế trong kỳ.',
        status: 'approved',
      });
    }

    assert.equal(index.count, 10);
    assert.equal(index.getTokenCountForSlot(s0), tokenizeDemfText('Thuế đặc thù ZQX-900 Áp dụng mức thuế ZQX-900 ưu đãi.').length);
    assert.equal(index.dfMap.get('thuế'), 10);
    assert.equal(index.dfMap.get('zqx-900'), 2);
    assert.ok(index.totalTokens > 0);
    assert.ok(Math.abs(index.avgDocLen - index.totalTokens / 10) < 1e-9);

    // Rare term + shorter document length yields strictly higher BM25 / lexical score than bloated doc
    const hits = index.searchTopK('thuế ZQX-900', { limit: 5, minScore: -1 });
    const shortHit = hits.find((item) => item.record.id === 'bm-short')!;
    const longHit = hits.find((item) => item.record.id === 'bm-long')!;
    assert.ok(shortHit && longHit);
    assert.ok((shortHit.bm25Raw ?? 0) > (longHit.bm25Raw ?? 0));
    assert.ok((shortHit.lexicalScore ?? 0) > (longHit.lexicalScore ?? 0));
    assert.ok((shortHit.lexicalScore ?? 0) < 1 && (shortHit.lexicalScore ?? 0) > 0);
    assert.ok(Math.abs((shortHit.lexicalScore ?? 0) - (shortHit.bm25Raw ?? 0) / ((shortHit.bm25Raw ?? 0) + 1.5)) < 1e-9);

    // Verify exact S = 0.7 * V + 0.3 * K
    const expectedS = 0.7 * (shortHit.vectorScore ?? 0) + 0.3 * (shortHit.lexicalScore ?? 0);
    assert.ok(Math.abs(shortHit.score - expectedS) < 1e-9);

    // Edit existing record updates totalTokens & dfMap without leaks
    const prevTokens = index.totalTokens;
    index.upsertRecord({
      id: 'bm-short',
      source: 'learned',
      question: 'Mã mới KLM-777',
      answer: 'Chỉ chứa KLM-777.',
      status: 'approved',
    });
    assert.equal(index.dfMap.get('zqx-900'), 1);
    assert.equal(index.dfMap.get('klm-777'), 1);
    assert.ok(index.totalTokens < prevTokens);

    // Delete + compact keeps identifierIndex and global stats accurate
    assert.equal(index.deleteRecord('learned', `bm-common-0`), true);
    assert.equal(index.deleteRecord('learned', 'bm-long'), true);
    assert.equal(index.dfMap.get('zqx-900'), undefined);
    assert.equal(index.count, 8);
    index.compact();
    assert.equal(index.slotCount, 8);
    assert.equal(index.getTokenCountForSlot(0) > 0, true);
    const afterCompactHit = index.searchTopK('KLM-777', { limit: 1, minScore: -1 });
    assert.equal(afterCompactHit[0]?.record.id, 'bm-short');
    assert.equal(s1 >= 0, true);
  });

  test('3. Stage 1 identifierIndex rescues exact document codes outside Top-30 vector cosine winners', () => {
    const index = new FlatKnowledgeIndexBuffer({ initialSlotCapacity: 64, initialBlobCapacity: 4096 });
    const targetSlot = index.upsertRecord({
      id: 'target-nd12',
      source: 'custom',
      question: 'Nghị định 12/2024/NĐ-CP Điều 15',
      answer: 'Mức phạt hành chính lưu trữ hồ sơ ngân sách.',
      status: 'approved',
    });

    // Insert 35 distractors aligned with the query's prose ("quy định xử phạt hành chính")
    // so target-nd12 falls outside the pure-vector Stage 1 Top-30 pool.
    for (let i = 0; i < 35; i += 1) {
      index.upsertRecord({
        id: `distractor-${100 + i}`,
        source: 'bundled',
        question: `Quy định xử phạt hành chính mục ${100 + i}`,
        answer: `Quy định xử phạt hành chính mục ${100 + i}.`,
        status: 'approved',
      });
    }

    const query = 'Quy định xử phạt hành chính 12/2024/NĐ-CP Điều 15';
    // Verify pure-vector Top-30 (Float32Array only) misses target-nd12!
    const queryVec = embedTextOffline(query, OFFLINE_EMBEDDING_DIMENSIONS);
    const pureVectorTop30 = index.searchTopK(queryVec, { limit: 30, minScore: -1 });
    assert.equal(pureVectorTop30.some((item) => item.slot === targetSlot), false);

    // Hybrid string query MUST rescue target-nd12 via identifierIndex into Stage 1 and rank it #1 in Stage 2!
    const rescued = index.searchTopK(query, { limit: 5, minScore: -1 });
    assert.ok(rescued.some((item) => item.record.id === 'target-nd12'));
    assert.equal(rescued[0]?.record.id, 'target-nd12');
    assert.ok((rescued[0]?.matchedIdentifiers?.length ?? 0) >= 1);

    // Also verify ABC-123 rescue
    index.upsertRecord({
      id: 'target-abc',
      source: 'learned',
      question: 'Quy định xử phạt hành chính ABC-123',
      answer: 'Biểu mẫu ABC-123 dùng cho kiểm kê cuối năm.',
      status: 'approved',
    });
    const abcRescued = index.searchTopK('Quy định xử phạt hành chính ABC-123', {
      limit: 3,
      minScore: -1,
    });
    assert.equal(abcRescued[0]?.record.id, 'target-abc');
  });

  test('4. enforces 3-tier accuracy thresholds including coverage/source validation on Tier 1 and anti-hallucination Tier 3', () => {
    assert.equal(TIER1_DIRECT_THRESHOLD, 0.85);
    assert.equal(TIER2_LLM_THRESHOLD, 0.55);

    const validEntry = {
      id: 'k-1',
      question: 'Nghị định 12/2024/NĐ-CP quy định điều gì?',
      answer: 'Quy định xử phạt hành chính trong lĩnh vực thương mại.',
      source: 'custom',
      status: 'approved',
    };

    // Tier 1: S >= 0.85, valid source, sufficient coverage -> verbatim + source, NO LLM
    const t1 = evaluateAnswerTier(
      { status: 'matched', answer: validEntry.answer, question: 'Nghị định 12/2024/NĐ-CP quy định điều gì?', score: 0.89, questionCoverage: 1, entry: validEntry },
      'Nghị định 12/2024/NĐ-CP quy định điều gì?',
    );
    assert.equal(t1.tier, 1);
    assert.equal(t1.directAnswerEligible, true);
    assert.equal(t1.useLLM, false);
    assert.equal(
      formatTier1DirectAnswer(validEntry),
      'Quy định xử phạt hành chính trong lĩnh vực thương mại.\n\nNguồn: Kho tùy chỉnh',
    );

    // Tier 1 blocked when long query only matches a small code -> demoted to Tier 2
    const smallCodeEntry = {
      id: 'k-code',
      question: 'ABC-123',
      answer: 'Mã ABC-123 là ký hiệu lưu trữ.',
      source: 'learned',
      status: 'approved',
    };
    const longQuery = 'Hãy giải thích toàn bộ quy trình kiểm toán nội bộ giải ngân vốn đầu tư công và quyết toán thuế theo mã ABC-123';
    assert.equal(evaluateDirectAnswerCoverage(longQuery, smallCodeEntry, undefined, ['abc-123']), false);
    const demoted = evaluateAnswerTier(
      { status: 'matched', answer: smallCodeEntry.answer, question: longQuery, score: 0.90, matchedIdentifiers: ['abc-123'], entry: smallCodeEntry },
      longQuery,
    );
    assert.equal(demoted.tier, 2);
    assert.equal(demoted.directAnswerEligible, false);
    assert.equal(demoted.useLLM, true);
    assert.equal(demoted.reason, 'insufficient_coverage');

    // Tier 1 blocked when source is missing/invalid -> demoted to Tier 2
    const noSourceEval = evaluateAnswerTier(
      { status: 'matched', answer: 'Nội dung', question: 'abc', score: 0.91, questionCoverage: 1, entry: { id: 'x', question: 'abc', answer: 'Nội dung' } },
      'abc',
    );
    assert.equal(noSourceEval.tier, 2);
    assert.equal(noSourceEval.reason, 'invalid_source');

    // Tier 2: 0.55 <= S < 0.85 -> LLM synthesis
    const t2 = evaluateAnswerTier(
      { status: 'ambiguous', answer: validEntry.answer, question: 'Nghị định 12/2024/NĐ-CP', score: 0.72, entry: validEntry },
      'Nghị định 12/2024/NĐ-CP',
    );
    assert.equal(t2.tier, 2);
    assert.equal(t2.useLLM, true);

    // Tier 3: S < 0.55 -> NEVER call LLM
    const t3 = evaluateAnswerTier(
      { status: 'ambiguous', answer: validEntry.answer, question: 'Không liên quan', score: 0.54, entry: validEntry },
      'Không liên quan',
    );
    assert.equal(t3.tier, 3);
    assert.equal(t3.useLLM, false);
    assert.ok(TIER3_INSUFFICIENT_DATA_MESSAGE.includes('/learn'));
  });

  test('5. Gemma 3 buildAlternatingChatMessages enforces user/assistant alternation, grounded prompt, and Top-3 source labels', () => {
    const context = buildLLMContext(
      {
        status: 'ambiguous',
        answer: 'Mức phạt tối đa là 10 triệu.',
        question: 'Mức phạt Điều 15',
        score: 0.71,
        entry: { id: 'e1', question: 'Mức phạt Điều 15', answer: 'Mức phạt tối đa là 10 triệu.', source: 'custom' },
      },
      [
        { id: 'e1', generationId: 'g1', question: 'Mức phạt Điều 15', answer: 'Mức phạt tối đa là 10 triệu.', source: 'custom', vectorKeys: [], status: 'approved', score: 0.71 },
        { id: 'e2', generationId: 'g1', question: 'Thời hạn nộp phạt Điều 15', answer: 'Nộp trong 10 ngày.', source: 'learned', vectorKeys: [], status: 'approved', score: 0.65 },
        { id: 'e3', generationId: 'g1', question: 'Thẩm quyền xử phạt Điều 15', answer: 'Chủ tịch UBND cấp huyện.', source: 'pack', vectorKeys: [], status: 'approved', score: 0.60 },
        { id: 'e4', generationId: 'g1', question: 'Bản ghi thứ 4 không lấy', answer: 'Bỏ qua bản ghi thứ 4.', source: 'bundled', vectorKeys: [], status: 'approved', score: 0.50 },
      ],
      'Mức phạt Điều 15',
      { includeSource: true },
    );
    assert.equal(context.length, 3);
    assert.deepEqual(context.map((item) => item.source), ['custom', 'learned', 'pack']);

    const messages = buildAlternatingChatMessages({
      prompt: 'Tổng hợp mức phạt và thời hạn theo Điều 15',
      history: [
        { role: 'user', content: 'Hỏi về Nghị định 12/2024/NĐ-CP' },
        { role: 'assistant', content: 'Bạn muốn hỏi điều khoản nào?' },
      ],
      context,
    });
    assert.deepEqual(messages.map((m) => m.role), ['user', 'assistant', 'user']);
    assert.equal(messages.some((m) => m.role === 'system'), false);
    assert.ok(messages[0].content.includes(LLM_SYSTEM_PROMPT));
    assert.ok(messages[0].content.includes('<reference_data>'));
    assert.ok(messages[0].content.includes('Nguồn dữ liệu: Kho tùy chỉnh'));
    assert.ok(messages[0].content.includes('Nguồn dữ liệu: Người dùng dạy'));
    assert.ok(messages[0].content.includes('Nguồn dữ liệu: Gói kiến thức'));
  });

  test('6. conversational query expansion resolves multi-turn follow-ups while filtering /learn, /help, and greetings without mutating original query', () => {
    const history: ChatMessage[] = [
      { id: 'u1', sender: 'user', text: 'Nghị định 12/2024/NĐ-CP xử phạt gì?' },
      { id: 'b1', sender: 'bot', text: 'Quy định xử phạt hành chính...' },
      { id: 'u2', sender: 'user', text: '/learn quy trình | bước 1' },
      { id: 'b2', sender: 'bot', text: 'Đã học xong.' },
      { id: 'u3', sender: 'user', text: '/help' },
      { id: 'b3', sender: 'bot', text: HELP_COMMAND_MESSAGE },
      { id: 'u4', sender: 'user', text: 'Xin chào' },
      { id: 'b4', sender: 'bot', text: 'Chào bạn!' },
      { id: 'u5', sender: 'user', text: 'Cảm ơn bạn' },
      { id: 'b5', sender: 'bot', text: 'Không có gì.' },
    ];

    const expanded = expandConversationalQuery('vậy mức phạt thế nào?', history);
    assert.equal(expanded.wasExpanded, true);
    assert.deepEqual(expanded.contextQuestions, ['Nghị định 12/2024/NĐ-CP xử phạt gì?']);
    assert.ok(expanded.expandedQuery.includes('Nghị định 12/2024/NĐ-CP xử phạt gì?'));
    assert.ok(expanded.expandedQuery.includes('vậy mức phạt thế nào?'));
    assert.equal(expanded.expandedQuery.includes('/learn'), false);
    assert.equal(expanded.expandedQuery.includes('/help'), false);
    assert.equal(expanded.expandedQuery.includes('Xin chào'), false);
    assert.equal(expanded.expandedQuery.includes('Cảm ơn'), false);

    // Multi-hop follow-up: previous turn was itself a follow-up, preserves root subject too
    const multiHopHistory: ChatMessage[] = [
      ...history,
      { id: 'u6', sender: 'user', text: 'vậy mức phạt thế nào?' },
      { id: 'b6', sender: 'bot', text: 'Mức phạt từ 2 đến 5 triệu.' },
    ];
    const multiHop = expandConversationalQuery('còn trường hợp kia?', multiHopHistory);
    assert.equal(multiHop.wasExpanded, true);
    assert.deepEqual(multiHop.contextQuestions, [
      'Nghị định 12/2024/NĐ-CP xử phạt gì?',
      'vậy mức phạt thế nào?',
    ]);

    // When no valid prior questions exist, keep original query unchanged
    const onlyNoise: ChatMessage[] = [
      { id: 'n1', sender: 'user', text: 'Xin chào Demi' },
      { id: 'n2', sender: 'user', text: '/help' },
      { id: 'n3', sender: 'user', text: 'ok' },
    ];
    const noContext = expandConversationalQuery('chi tiết hơn đi', onlyNoise);
    assert.equal(noContext.wasExpanded, false);
    assert.equal(noContext.expandedQuery, 'chi tiết hơn đi');
  });

  test('7. controller falls back to loaded Gemma 3 270M on Tier 3 with disclaimer note while keeping unknownQuestion unmutated, and returns insufficient message when unloaded', async () => {
    const retrievedQueries: string[] = [];
    let messages: ChatMessage[] = [
      { id: 'u1', sender: 'user', text: 'Chủ đề lượng tử ABC-999' },
      { id: 'b1', sender: 'bot', text: 'Đã ghi nhận.' },
    ];
    const replies: Array<{ text: string; meta: Record<string, unknown> }> = [];
    let llmCalled = 0;
    let lastFallbackMode: unknown;

    const makeController = (status: string) => createChatController({
      setMessages: (updater) => {
        messages = typeof updater === 'function' ? updater(messages) : updater;
      },
      getMessages: () => messages,
      knowledgeData: { qaData: [] },
      searchClientRef: {
        current: {
          searchDetailed: async (query: string) => {
            retrievedQueries.push(query);
            return {
              result: { status: 'unknown', answer: 'Không rõ', score: 0.25, question: query },
              candidates: [],
            };
          },
        } as unknown as StubSearchClient,
      },
      indexReadyRef: { current: true },
      clearAllTimers: () => {},
      setIsTyping: () => {},
      setIsStreaming: () => {},
      appendBotReply: () => {},
      handleLearnCommand: () => {},
      handleImportButtonClick: () => {},
      handleExportButtonClick: () => {},
      clearLLMIdleUnload: () => {},
      thinkingTimerRef: { current: null },
      llmState: { status, progress: null, error: '', modelId: '', device: 'wasm', dtype: 'int8', cached: true },
      llmClientRef: {
        current: {
          generate: async (payload: { fallbackMode?: unknown }, callbacks?: { onToken?: (t: string) => void }) => {
            llmCalled += 1;
            lastFallbackMode = payload.fallbackMode;
            callbacks?.onToken?.('Trả lời từ Gemma 3 cục bộ.');
            return {};
          },
        } as unknown as Parameters<typeof createChatController>[0]['llmClientRef']['current'],
      },
      setUnknownQuestions: () => {},
      startTypewriterReply: (text, metadata = {}) => {
        replies.push({ text, meta: metadata });
      },
      scheduleLLMIdleUnload: () => {},
      beginLLMGeneration: () => 1,
      activeBotIdRef: { current: null },
      setLLMState: () => {},
      isCurrentLLMGeneration: () => true,
      stopStreamingCleanly: () => {},
      clearConversation: () => {},
    });

    // When LLM is loaded, Tier 3 falls back to Gemma 3 270M with disclaimer & unmutated unknownQuestion
    makeController('loaded').handleSendMessage('chi tiết hơn đi');
    await new Promise((resolve) => setTimeout(resolve, 30));

    assert.equal(llmCalled, 1);
    assert.equal(lastFallbackMode, true);
    assert.equal(retrievedQueries.length, 1);
    assert.ok(retrievedQueries[0].includes('Chủ đề lượng tử ABC-999'));
    assert.ok(retrievedQueries[0].includes('chi tiết hơn đi'));
    const appendedUser = messages.find((m) => m.sender === 'user' && m.id !== 'u1');
    assert.equal(appendedUser?.text, 'chi tiết hơn đi');
    const fallbackBot = messages.find((m) => m.sender === 'bot' && m.aiMode === 'llm');
    assert.equal(fallbackBot?.llmFallback, true);
    assert.equal(fallbackBot?.llmFallbackNote, LLM_LOCAL_FALLBACK_NOTE);
    assert.equal(fallbackBot?.unknownQuestion, 'chi tiết hơn đi');
    assert.equal(fallbackBot?.text, 'Trả lời từ Gemma 3 cục bộ.');

    // When LLM is NOT loaded, Tier 3 still returns TIER3_INSUFFICIENT_DATA_MESSAGE without calling LLM
    llmCalled = 0;
    makeController('not-loaded').handleSendMessage('chưa nạp model');
    await new Promise((resolve) => setTimeout(resolve, 160));
    assert.equal(llmCalled, 0);
    assert.equal(replies.length, 1);
    assert.equal(replies[0].meta.unknownQuestion, 'chưa nạp model');
    assert.equal(replies[0].text, TIER3_INSUFFICIENT_DATA_MESSAGE);

    // JS fallback parity check for chatbotEngine & textNormalization when WASM normalizer is null
    installWasmTextNormalizer(null);
    assert.equal(normalizeText('Điều 15: 12/2024/NĐ-CP!'), 'điều 15 12 2024 nđ cp');
    const jsOnlyMatch = findBestAnswer('Điều 15 là gì?', [
      { id: 'js-1', question: 'Điều 15 là gì?', answer: 'Quy định về hợp đồng.', source: 'learned', status: 'approved' },
    ]);
    assert.equal(jsOnlyMatch.status, 'matched');
    assert.equal(jsOnlyMatch.score, 1);
    assert.equal(computeQueryCoverage('Điều 15 12/2024/NĐ-CP', 'Điều 15', 'Áp dụng 12/2024/NĐ-CP'), 1);
  });

  test('8. DEMF v2 mathematical & boundary safety: zero-norm vectors, empty/punctuation queries, compact(), and strict alternation', () => {
    // tryNormalizeQueryVectorL2 boundary cases
    assert.equal(tryNormalizeQueryVectorL2(new Float32Array(8)), null);
    const alreadyUnit = new Float32Array([1, 0, 0, 0]);
    assert.equal(tryNormalizeQueryVectorL2(alreadyUnit), alreadyUnit);
    const scaledInput = new Float32Array([3e-20, 4e-20, 0, 0]);
    const normalizedTiny = tryNormalizeQueryVectorL2(scaledInput);
    assert.ok(normalizedTiny !== null && normalizedTiny !== scaledInput);
    assert.ok(Math.abs(normalizedTiny[0] - 0.6) < 1e-5);
    assert.ok(Math.abs(normalizedTiny[1] - 0.8) < 1e-5);
    assert.throws(() => tryNormalizeQueryVectorL2(new Float32Array([1, Number.NaN, 0])), TypeError);
    assert.throws(() => tryNormalizeQueryVectorL2(new Float32Array([Number.POSITIVE_INFINITY, 0])), TypeError);

    // Empty corpus & zero-token / punctuation queries never yield NaN/Infinity
    const demf = new FlatKnowledgeIndexBuffer({ dimensions: 128, initialSlotCapacity: 16, initialBlobCapacity: 512 });
    assert.equal(demf.avgDocLen, 0);
    assert.deepEqual(demf.searchTopK('   '), []);
    assert.deepEqual(demf.searchTopK('???!!!@@@###$$$'), []);
    assert.deepEqual(demf.searchTopK(new Float32Array(128)), []);

    // Insert punctuation-only record + published record + normal records, then delete & compact()
    demf.upsertRecord({ id: 'punct-1', source: 'learned', question: '---', answer: '...', status: 'approved' });
    demf.upsertRecord({ id: 'pub-1', source: 'custom', question: 'Nghị định 12/2024/NĐ-CP là gì?', answer: 'Văn bản mẫu đã phát hành.', status: 'published' });
    demf.upsertRecord({ id: 'tmp-1', source: 'learned', question: 'Bản ghi tạm để xóa', answer: 'Sẽ bị xóa trước compact.', status: 'approved' });
    assert.equal(demf.count, 3);
    assert.equal(demf.deleteRecord('learned', 'tmp-1'), true);
    demf.compact();

    assert.equal(demf.count, 2);
    assert.equal(demf.slotCount, 2);
    assert.ok(demf.totalTokens > 0);
    assert.ok(Number.isFinite(demf.avgDocLen));
    assert.deepEqual(demf.searchTopK('   '), []);
    assert.deepEqual(demf.searchTopK('!@#$%^&*()_+-='), []);

    const hits = demf.searchTopK('Nghị định 12/2024/NĐ-CP', { approvedOnly: true, minScore: 0 });
    assert.ok(hits.length >= 1);
    assert.equal(hits[0].record.id, 'pub-1');
    for (const hit of hits) {
      assert.ok(Number.isFinite(hit.score));
      assert.ok(hit.score >= 0 && hit.score <= 1);
      if (hit.lexicalScore !== undefined) assert.ok(Number.isFinite(hit.lexicalScore));
      if (hit.bm25Raw !== undefined) assert.ok(Number.isFinite(hit.bm25Raw));
    }

    // Strict Gemma 3 user/assistant alternation when history contains commands, empty replies, or duplicate roles
    const normalizedHist = normalizeConversationHistory([
      { role: 'user', content: 'Hỏi đầu tiên' },
      { role: 'user', content: 'Hỏi nối tiếp chưa có phản hồi' },
      { role: 'assistant', content: '   ' },
      { role: 'assistant', content: 'Trả lời hợp lệ' },
      { role: 'assistant', content: 'Trả lời bổ sung cùng role' },
      { role: 'user', content: 'Câu hỏi kết bị treo chưa có assistant' },
    ]);
    assert.deepEqual(
      normalizedHist.map((item) => item.role),
      ['user', 'assistant'],
    );
    const alternatingPrompt = buildAlternatingChatMessages({
      prompt: 'Hỏi tiếp theo',
      history: normalizedHist,
    });
    assert.deepEqual(
      alternatingPrompt.map((item) => item.role),
      ['user', 'assistant', 'user'],
    );
    const fallbackPrompt = buildAlternatingChatMessages({
      prompt: 'Giải thích ngắn về lực hấp dẫn',
      history: [],
      context: [],
      fallbackMode: true,
    });
    assert.ok(fallbackPrompt[0].content.includes(LLM_FALLBACK_SYSTEM_PROMPT));
    assert.equal(fallbackPrompt[0].content.includes('<reference_data>'), false);
  });

  test('9. FlatKnowledgeIndexBuffer rescues paraphrased and diacritic-free Vietnamese /learn entries via folded keyword/BM25 index', () => {
    const index = new FlatKnowledgeIndexBuffer({ initialSlotCapacity: 64, initialBlobCapacity: 4096 });
    index.upsertRecord({
      id: 'demi-intro',
      source: 'learned',
      question: 'DEMI là gì?',
      answer: 'DEMI là trợ lý AI đa lĩnh vực hỗ trợ tra cứu và học tập cục bộ.',
      keywords: ['demi', 'tro ly demi', 'gioi thieu'],
      status: 'approved',
    });

    for (let i = 0; i < 40; i += 1) {
      index.upsertRecord({
        id: `filler-${i}`,
        source: 'bundled',
        question: `Giới thiệu ngắn gọn về chủ đề số ${i}`,
        answer: `Giới thiệu ngắn gọn giúp tôi hiểu thêm về chủ đề ${i}.`,
        status: 'approved',
      });
    }

    const paraphrased = index.searchTopK('Giới thiệu ngắn gọn về trợ lý DEMI giúp tôi', {
      limit: 5,
      minScore: 0.05,
    });
    assert.ok(paraphrased.length > 0);
    assert.equal(paraphrased[0].record.id, 'demi-intro');
    assert.ok((paraphrased[0].lexicalScore ?? 0) > 0.4);

    const folded = index.searchTopK('tro ly demi', {
      limit: 5,
      minScore: 0.05,
    });
    assert.ok(folded.length > 0);
    assert.equal(folded[0].record.id, 'demi-intro');

    const ragContext = buildLLMContext(
      {
        status: 'unknown',
        answer: paraphrased[0].record.answer,
        question: 'Giới thiệu ngắn gọn về trợ lý DEMI giúp tôi',
        score: paraphrased[0].score,
        entry: { ...paraphrased[0].record },
      },
      [
        {
          id: paraphrased[0].record.id,
          generationId: 'g1',
          source: paraphrased[0].record.source,
          question: paraphrased[0].record.question,
          answer: paraphrased[0].record.answer,
          keywords: paraphrased[0].record.keywords,
          vectorKeys: [],
          status: 'approved',
          score: paraphrased[0].score,
        },
      ],
      'Giới thiệu ngắn gọn về trợ lý DEMI giúp tôi',
      { includeSource: true },
    );
    assert.equal(ragContext.length, 1);
    assert.equal(ragContext[0].source, 'learned');
  });

  test('10. Export, streaming backup, and FlatKnowledgeIndexBuffer.compact() preserve all 100 records without 50% loss', async () => {
    await deleteKnowledgeDatabase();
    const learned100 = Array.from({ length: 100 }, (_, i) => ({
      id: `export-l-${String(i + 1).padStart(3, '0')}`,
      question: `Chủ đề học tập số ${i + 1} mã ${i * 7919}`,
      answer: `Nội dung trả lời đã học số ${i + 1}.`,
      keywords: [`hoc-${i + 1}`],
      status: 'approved',
    }));
    const custom100 = Array.from({ length: 100 }, (_, i) => ({
      id: `export-c-${String(i + 1).padStart(3, '0')}`,
      question: `Kho tùy chỉnh số ${i + 1}`,
      answer: `Nội dung tùy chỉnh số ${i + 1}.`,
      keywords: [`tuychinh-${i + 1}`],
    }));

    await putKnowledgeRecords(learned100, { source: 'learned' });
    await putKnowledgeRecords(custom100, { source: 'custom' });

    const storage = new MemoryStorage();
    const baseData = { suggestedQuestions: [], legalSources: [], qaData: [] };
    const backup = await exportFullBackup(baseData, storage);
    const exportedStorage = backup.storage as Record<string, Array<{ id: string }>>;
    assert.equal(exportedStorage[LEARNED_KEY].length, 100);
    assert.equal(exportedStorage[CUSTOM_KNOWLEDGE_KEY].length, 100);
    assert.equal(new Set(exportedStorage[LEARNED_KEY].map((r) => r.id)).size, 100);
    assert.equal(new Set(exportedStorage[CUSTOM_KNOWLEDGE_KEY].map((r) => r.id)).size, 100);

    const streamText = await new Response(createKnowledgeBackupStream({ chunkSize: 17 })).text();
    const lines = streamText.trim().split('\n').map((entry) => JSON.parse(entry) as { type: string; records?: unknown[] | number });
    const endLine = lines.at(-1);
    const streamedCount = lines
      .filter((entry) => entry.type === 'chunk' && Array.isArray(entry.records))
      .reduce((sum, entry) => sum + (entry.records as unknown[]).length, 0);
    assert.equal(streamedCount, 200);
    assert.equal(endLine?.type, 'end');
    assert.equal(endLine?.records, 200);

    // Local SQLite store must still retain all 100 learned + 100 custom records after export.
    assert.equal(await countKnowledgeRecords('learned'), 100);
    assert.equal(await countKnowledgeRecords('custom'), 100);

    // DEMF v2 FlatKnowledgeIndexBuffer must retain all 100 records and consistent metaTable length after compact().
    const flatIndex = new FlatKnowledgeIndexBuffer({ initialSlotCapacity: 16, initialBlobCapacity: 1024 });
    flatIndex.clear('export-100-gen');
    for (const record of learned100) {
      flatIndex.upsertRecord({ ...record, source: 'learned' });
    }
    assert.equal(flatIndex.count, 100);
    assert.equal(flatIndex.metaTable.length, flatIndex.slotCapacity * 12);
    flatIndex.compact();
    assert.equal(flatIndex.count, 100);
    assert.equal(flatIndex.slotCount, 100);
    assert.equal(flatIndex.metaTable.length, flatIndex.slotCapacity * 12);
    const idsAfterCompact = new Set<string>();
    for (let slot = 0; slot < flatIndex.slotCount; slot += 1) {
      const decoded = flatIndex.decodeSlot(slot);
      if (decoded) idsAfterCompact.add(decoded.id);
    }
    assert.equal(idsAfterCompact.size, 100);
  });
});
