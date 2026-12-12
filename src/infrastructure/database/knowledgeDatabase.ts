import {
  assertValidKnowledgeSource,
  collectPaginatedRecords,
  hasValidKnowledgeHistoryEntries,
  mergePretrainedEmbeddingSnapshot,
  normalizeCategoryFilter,
  normalizeKnowledgeRecordBase,
  normalizeText,
} from './../../utils/textNormalization.ts';
import { getOfflineVectorKeys } from './../../engines/retrieval/embeddingEngine.ts';
import {
  initSqliteKnowledgeDb,
  closeSqliteKnowledgeDb,
  isRemoteKnowledgeStore,
  remoteKnowledgeInvoke,
  remoteKnowledgeStoreInvoke,
  acquireLegacyKnowledgeWriteBarrier,
  renewLegacyKnowledgeWriteBarrier,
  releaseLegacyKnowledgeWriteBarrier,
  putKnowledgeRecordsSqlite,
  enableGenerationCutoverSqlite,
  switchActiveGenerationSqlite,
  sqliteActiveGenerationId,
  sqliteGetMetadataValue,
  sqliteSetMetadataValue,
  sqliteGetRecordsByIds,
  sqliteGetVersions,
  sqliteGetVersionPage,
  sqliteGetReviewProposals,
  sqliteGetReviewPage,
  sqliteGetPage,
  sqliteListRecords,
  sqliteCountRecords,
  sqliteSearchCandidates,
  sqliteSearchKnowledgeVectors,
  sqliteSearchPretrainedKnowledgeVectors,
  sqliteSearchHybridCandidates,
  sqlitePutKnowledgeRecord,
  sqliteDeleteKnowledgeRecord,
  sqliteReplaceKnowledgeSource,
  sqliteReplaceKnowledgePack,
  sqliteRemoveKnowledgePack,
  sqliteMergeKnowledgeHistory,
  sqliteCreateKnowledgeReviewProposal,
  sqliteResolveKnowledgeReviewProposal,
  sqliteRebuildPretrainedEmbeddingIndex,
  sqliteClearPretrainedEmbeddingIndex,
  sqliteListGenerations,
  sqliteVerifyGeneration,
  sqliteReadCutoverConfig,
  sqliteReadActivePointer,
  sqliteEnsureActiveGeneration,
  sqlitePurgeAllData,
  onSqliteGenerationEvent,
  isReservedKnowledgeMetadataKey,
} from './generationIndexing.ts';
import type {
  GenerationKnowledgeRecord,
  HybridSearchOptions,
  SqliteDatabase,
  WriteBarrierToken,
} from './generationIndexing.ts';

const KNOWLEDGE_BATCH_SIZE = 250;
const MAX_SEARCH_CANDIDATES_PER_TERM = 120;

type KnowledgeSource = 'bundled' | 'custom' | 'learned' | 'pack';
type KnowledgeRecord = Record<string, unknown>;
type GenerationMessage = {
  type?: string;
  [key: string]: unknown;
};
type GenerationListener = (message: GenerationMessage) => void;
type BroadcastChannelWithUnref = BroadcastChannel & { unref?: () => void };
export type KnowledgeProgress =
  | { processed: number; total: number; skipped?: number }
  | { generationId?: string; phase?: string; copied?: number };
type ProgressCallback = (progress: KnowledgeProgress) => void | Promise<void>;

interface PointerSnapshotExpectation {
  expectedGenerationId?: string | null;
  expectedPointerRevision?: number | null;
}

function assertKnowledgeSource(source: unknown): KnowledgeSource {
  return assertValidKnowledgeSource(source, `Nguồn kiến thức không hợp lệ: ${source}.`) as KnowledgeSource;
}

let databasePromise: Promise<SqliteDatabase> | undefined;
let generationBroadcastChannel: BroadcastChannelWithUnref | null = null;
const generationChangeListeners = new Set<GenerationListener>();

function knowledgeStoreUnavailable(): Error {
  return new Error('Kho kiến thức không khả dụng trong môi trường này.');
}

/**
 * [SQLITE] Resolves the SQLite store. Regular tabs persist through the OPFS
 * SAH pool; incognito tabs and Node tests fall back to :memory: on the WASM
 * linear memory. Throws when sqlite-wasm cannot initialize at all.
 */
async function resolveSqliteKnowledgeDb(): Promise<SqliteDatabase> {
  const db = await initSqliteKnowledgeDb();
  if (!db) throw knowledgeStoreUnavailable();
  return db;
}

/**
 * Routes a knowledge operation to the dedicated worker when the remote store
 * is active; returns null so callers fall through to the local SQLite path.
 */
function invokeKnowledge(method: string, args: unknown[] = []): Promise<never> | null {
  return isRemoteKnowledgeStore() ? remoteKnowledgeInvoke(method, args) : null;
}

/**
 * Store-level remote dispatch (db-store-invoke) for calls that need the raw
 * SqliteDatabase handle inside the worker. Returns null on the local path.
 */
function invokeKnowledgeStore(method: string, args: unknown[]): Promise<never> | null {
  return isRemoteKnowledgeStore() ? remoteKnowledgeStoreInvoke(method, args) : null;
}

/** [SQLITE] Resolves the SQLite store + active generation for read paths. */
async function resolveSqliteReadDb({
  expectedGenerationId = null,
  expectedPointerRevision = null,
}: PointerSnapshotExpectation = {}): Promise<{ db: SqliteDatabase; generationId: string }> {
  const db = await initSqliteKnowledgeDb();
  if (!db) throw knowledgeStoreUnavailable();
  // Mirror the open-time bootstrap: readers observe an initialized
  // gen-initial generation instead of an empty pointer.
  sqliteEnsureActiveGeneration(db);
  const pointer = sqliteReadActivePointer(db);
  const generationId = pointer?.generationId || sqliteActiveGenerationId(db);
  if (!generationId) throw knowledgeStoreUnavailable();
  // [SQLITE] Mirror the retired IDB repository pin checks: stale snapshot
  // readers must fail with GENERATION_CHANGED instead of reading new state.
  if (expectedGenerationId != null && generationId !== expectedGenerationId) {
    const error = new Error(
      `Active generation changed (expected ${expectedGenerationId}, got ${generationId}).`
    ) as Error & { code?: string };
    error.code = 'GENERATION_CHANGED';
    throw error;
  }
  if (expectedPointerRevision != null && pointer?.revision !== expectedPointerRevision) {
    const error = new Error(
      `Active generation snapshot changed (expected revision ${expectedPointerRevision}, got ${pointer?.revision}).`
    ) as Error & { code?: string };
    error.code = 'GENERATION_CHANGED';
    throw error;
  }
  return { db, generationId };
}

export function onGenerationChange(listener: GenerationListener): () => boolean {
  if (typeof listener !== 'function') throw new TypeError('listener must be a function.');
  generationChangeListeners.add(listener);
  // [SQLITE] SQLite-side generation events dispatch locally as well as over
  // BroadcastChannel; forward them to the same listener set.
  const unsubscribeSqlite = onSqliteGenerationEvent((message) => {
    try { listener(message as GenerationMessage); } catch { /* ignore */ }
  });
  return () => {
    const removed = generationChangeListeners.delete(listener);
    unsubscribeSqlite();
    return removed;
  };
}

function attachGenerationBroadcastListener() {
  if (typeof BroadcastChannel === 'undefined' || generationBroadcastChannel) return;
  try {
    generationBroadcastChannel = new BroadcastChannel('demi-generation') as BroadcastChannelWithUnref;
    generationBroadcastChannel.unref?.();
    generationBroadcastChannel.onmessage = (event: MessageEvent) => {
      for (const listener of generationChangeListeners) {
        try { listener(event.data as GenerationMessage); } catch { /* listener failure must not break sync */ }
      }
    };
  } catch {
    generationBroadcastChannel = null;
  }
}

function closeGenerationBroadcastListener() {
  if (!generationBroadcastChannel) return;
  try {
    generationBroadcastChannel.close();
  } catch {
    // ignore close error
  }
  generationBroadcastChannel = null;
}

function emitGenerationBroadcast(message: GenerationMessage) {
  for (const listener of generationChangeListeners) {
    try { listener(message); } catch { /* ignore */ }
  }
  if (typeof BroadcastChannel === 'undefined') return;
  try {
    const channel = new BroadcastChannel('demi-generation');
    channel.postMessage(message);
    channel.close();
  } catch {
    // BroadcastChannel unavailable or closing
  }
}

/**
 * [SQLITE] Opens (or reuses) the SQLite knowledge store and bootstraps the
 * initial active generation. The cached promise mirrors the retired
 * store opener: callers share one handle and init failures reset it.
 */
export function openKnowledgeDatabase(): Promise<SqliteDatabase> {
  // Remote mode: the worker owns the real SqliteDatabase handle which cannot
  // cross postMessage. Ping the store and return an opaque token; callers
  // only await this for readiness.
  const remote = invokeKnowledgeStore('sqliteEnsureActiveGeneration', []);
  if (remote) return remote;
  if (!databasePromise) {
    databasePromise = resolveSqliteKnowledgeDb().then((db) => {
      sqliteEnsureActiveGeneration(db);
      attachGenerationBroadcastListener();
      return db;
    });
    databasePromise.catch(() => { databasePromise = undefined; });
  }
  return databasePromise;
}

export function normalizeKnowledgeRecord(record: KnowledgeRecord, source = 'pack'): KnowledgeRecord {
  const { normalized, aliases } = normalizeKnowledgeRecordBase(record, source, {
    messages: {
      invalidSource: `Nguồn kiến thức không hợp lệ: ${source}.`,
    },
  });
  return {
    ...normalized,
    vectorKeys: getOfflineVectorKeys([
      normalized.question,
      normalized.answer,
      ...aliases,
    ].join(' ')),
  };
}

export const mergePretrainedEmbeddingIntoCurrentRecord = mergePretrainedEmbeddingSnapshot;

/**
 * Writes records in bounded transactions via GenerationKnowledgeRepository.
 * @param {Array<Record<string, unknown>>} records
 * @param {{
 *   source?: string,
 *   batchSize?: number,
 *   conflictPolicy?: 'replace' | 'skip',
 *   respectVerified?: boolean,
 *   prenormalized?: boolean,
 *   onProgress?: (progress: {
 *     written: number,
 *     skipped: number,
 *     total: number,
 *     batchesCompleted: number,
 *     nextOffset: number,
 *   }) => void | Promise<void>,
 * }} [options]
 */
export async function putKnowledgeRecords(records: KnowledgeRecord[], {
  source = 'pack',
  batchSize = KNOWLEDGE_BATCH_SIZE,
  conflictPolicy = 'replace',
  respectVerified = true,
  onProgress,
  prenormalized = false,
}: {
  source?: string;
  batchSize?: number;
  conflictPolicy?: string;
  respectVerified?: boolean;
  onProgress?: (progress: {
    written: number;
    skipped: number;
    total: number;
    batchesCompleted: number;
    nextOffset: number;
  }) => void | Promise<void>;
  prenormalized?: boolean;
} = {}) {
  const remoteResult = invokeKnowledge('putKnowledgeRecords', [records, {
    source,
    batchSize,
    conflictPolicy,
    respectVerified,
    onProgress,
    prenormalized,
  }]);
  if (remoteResult) return remoteResult;
  if (!Array.isArray(records)) {
    throw new TypeError('Danh sách kiến thức phải là một mảng.');
  }
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 2000) {
    throw new RangeError('batchSize phải nằm trong khoảng 1–2.000.');
  }
  if (!['replace', 'skip'].includes(conflictPolicy)) {
    throw new Error('conflictPolicy phải là "replace" hoặc "skip".');
  }
  if (onProgress !== undefined && typeof onProgress !== 'function') {
    throw new TypeError('onProgress phải là một hàm.');
  }

  // Normalize once up-front so both storage backends validate with the same
  // Vietnamese error messages and enforce the duplicate-ID guard.
  const normalized = prenormalized
    ? records
    : records.map((record) => normalizeKnowledgeRecord(record, source));
  if (!prenormalized) {
    const ids = new Set();
    for (const record of normalized) {
      if (ids.has(record.id)) {
        throw new Error(`ID bị trùng trong dữ liệu: ${record.id}.`);
      }
      ids.add(record.id);
    }
  }

  // [SQLITE] Primary path: stream batches into OPFS SQLite without
  // materializing a prepared array for the whole input.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return putKnowledgeRecordsSqlite(sqliteDb, normalized as GenerationKnowledgeRecord[], {
    source,
    batchSize,
    conflictPolicy,
    respectVerified,
    onProgress,
    prenormalized: true,
  });
}

export async function getKnowledgeRecordsByIds(ids: string[], {
  source = 'learned',
  expectedGenerationId = null,
  expectedPointerRevision = null,
}: {
  source?: string;
  expectedGenerationId?: string | null;
  expectedPointerRevision?: number | null;
} = {}): Promise<GenerationKnowledgeRecord[]> {
  const remoteResult = invokeKnowledge('getKnowledgeRecordsByIds', [ids, {
    source,
    expectedGenerationId,
    expectedPointerRevision,
  }]);
  if (remoteResult) return remoteResult;
  assertKnowledgeSource(source);
  if (!Array.isArray(ids) || ids.some((id) => typeof id !== 'string' || !id.trim())) {
    throw new TypeError('Danh sách ID kiến thức không hợp lệ.');
  }

  // [SQLITE] Primary read path when the SQLite store owns the active generation.
  const sqliteTarget = await resolveSqliteReadDb({ expectedGenerationId, expectedPointerRevision });
  return sqliteGetRecordsByIds(sqliteTarget.db, sqliteTarget.generationId, ids, { source });
}

export async function getKnowledgeMetadata(key: string) {
  const remoteResult = invokeKnowledge('getKnowledgeMetadata', [key]);
  if (remoteResult) return remoteResult;
  if (typeof key !== 'string' || !key.trim()) {
    throw new TypeError('Khóa metadata không hợp lệ.');
  }
  // [SQLITE] Primary metadata read when SQLite owns the knowledge store.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  const entry = sqliteGetMetadataValue(sqliteDb, key) as unknown;
  // User metadata is wrapped as { value, updatedAt }; lifecycle payloads
  // (cutover config, active pointer, barrier, restore journals) are stored
  // raw, mirroring the IDB entry.value semantics.
  if (entry && typeof entry === 'object' && !Array.isArray(entry) && 'value' in entry) {
    return (entry as { value?: unknown }).value;
  }
  return entry;
}

export async function setKnowledgeMetadata(key: string, value: unknown) {
  const remoteResult = invokeKnowledge('setKnowledgeMetadata', [key, value]);
  if (remoteResult) return remoteResult;
  if (typeof key !== 'string' || !key.trim()) {
    throw new TypeError('Khóa metadata không hợp lệ.');
  }
  if (isReservedKnowledgeMetadataKey(key)) {
    throw new Error(`Metadata key "${key}" is reserved for database lifecycle management.`);
  }
  // [SQLITE] Primary metadata write when SQLite owns the knowledge store.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  sqliteSetMetadataValue(sqliteDb, key, { value, updatedAt: new Date().toISOString() });
  return true;
}

export async function putKnowledgeRecord(record: KnowledgeRecord, { source = 'learned' }: { source?: string } = {}) {
  const remoteResult = invokeKnowledge('putKnowledgeRecord', [record, { source }]);
  if (remoteResult) return remoteResult;
  const normalized = normalizeKnowledgeRecord(record, source);
  // [SQLITE] Primary single-record write; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqlitePutKnowledgeRecord(sqliteDb, normalized, { source });
}

export async function getKnowledgeVersions(recordId: string, { source = 'learned' }: { source?: string } = {}) {
  const remoteResult = invokeKnowledge('getKnowledgeVersions', [recordId, { source }]);
  if (remoteResult) return remoteResult;
  if (typeof recordId !== 'string' || !recordId.trim()) {
    throw new TypeError('ID kiến thức cần xem phiên bản không hợp lệ.');
  }
  assertKnowledgeSource(source);
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteGetVersions(sqliteTarget.db, sqliteTarget.generationId, source, recordId);
}

export async function getKnowledgeVersionPage({
  afterKey = null,
  limit = 200,
  expectedGenerationId = null,
  expectedPointerRevision = null,
}: {
  afterKey?: string[] | null;
  limit?: number;
  expectedGenerationId?: string | null;
  expectedPointerRevision?: number | null;
} = {}) {
  const remoteResult = invokeKnowledge('getKnowledgeVersionPage', [{ afterKey, limit, expectedGenerationId, expectedPointerRevision }]);
  if (remoteResult) return remoteResult;
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
    (afterKey !== null && (!Array.isArray(afterKey) || afterKey.length !== 3 ||
      afterKey.some((part) => typeof part !== 'string')))) {
    throw new RangeError('Trang phiên bản kiến thức không hợp lệ.');
  }
  const sqliteTarget = await resolveSqliteReadDb({ expectedGenerationId, expectedPointerRevision });
  return sqliteGetVersionPage(sqliteTarget.db, sqliteTarget.generationId, { afterKey, limit });
}

export async function getKnowledgeReviewProposals({ status = 'pending_review' }: { status?: string } = {}) {
  const remoteResult = invokeKnowledge('getKnowledgeReviewProposals', [{ status }]);
  if (remoteResult) return remoteResult;
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteGetReviewProposals(sqliteTarget.db, sqliteTarget.generationId, { status });
}

export async function getKnowledgeReviewPage({
  afterId = null,
  limit = 200,
  expectedGenerationId = null,
  expectedPointerRevision = null,
}: {
  afterId?: string | null;
  limit?: number;
  expectedGenerationId?: string | null;
  expectedPointerRevision?: number | null;
} = {}) {
  const remoteResult = invokeKnowledge('getKnowledgeReviewPage', [{ afterId, limit, expectedGenerationId, expectedPointerRevision }]);
  if (remoteResult) return remoteResult;
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
    (afterId !== null && typeof afterId !== 'string')) {
    throw new RangeError('Trang đề xuất rà soát không hợp lệ.');
  }
  const sqliteTarget = await resolveSqliteReadDb({ expectedGenerationId, expectedPointerRevision });
  return sqliteGetReviewPage(sqliteTarget.db, sqliteTarget.generationId, { afterId, limit });
}

/**
 * @param {{ versions?: Record<string, unknown>[], reviews?: Record<string, unknown>[] }} [history]
 */
export async function mergeKnowledgeHistory({ versions = [], reviews = [] }: { versions?: Record<string, unknown>[]; reviews?: Record<string, unknown>[] } = {}) {
  const remoteResult = invokeKnowledge('mergeKnowledgeHistory', [{ versions, reviews }]);
  if (remoteResult) return remoteResult;
  if (!hasValidKnowledgeHistoryEntries(versions, reviews)) {
    throw new TypeError('Lịch sử kiến thức trong backup không hợp lệ.');
  }
  // [SQLITE] Primary history merge; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteMergeKnowledgeHistory(sqliteDb, { versions, reviews });
}

/**
 * @param {{ recordId: string, source?: string, proposedRecord: Record<string, unknown>, similarity?: number }} input
 * @returns {Promise<{
 *   proposalId: string,
 *   source: string,
 *   recordId: string,
 *   originalRecord: Record<string, unknown>,
 *   proposedRecord: Record<string, unknown>,
 *   basedOnVersionId: string,
 *   similarity: number | null,
 *   status: string,
 *   createdAt: string
 * }>}
 */
export async function createKnowledgeReviewProposal({
  recordId,
  source = 'learned',
  proposedRecord,
  similarity,
}: {
  recordId: string;
  source?: string;
  proposedRecord: KnowledgeRecord;
  similarity?: number | null;
}) {
  const remoteResult = invokeKnowledge('createKnowledgeReviewProposal', [{ recordId, source, proposedRecord, similarity }]);
  if (remoteResult) return remoteResult;
  if (typeof recordId !== 'string' || !recordId.trim()) {
    throw new TypeError('ID kiến thức cần rà soát không hợp lệ.');
  }
  assertKnowledgeSource(source);
  normalizeKnowledgeRecord({ ...proposedRecord, id: recordId }, source);
  // [SQLITE] Primary review proposal write; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteCreateKnowledgeReviewProposal(sqliteDb, { recordId, source, proposedRecord, similarity });
}

/**
 * @returns {Promise<
 *   { status: 'rejected' | 'stale' } |
 *   { status: 'accepted', record: Record<string, unknown> } |
 *   undefined
 * >}
 */
export async function resolveKnowledgeReviewProposal(proposalId: string, decision: string) {
  const remoteResult = invokeKnowledge('resolveKnowledgeReviewProposal', [proposalId, decision]);
  if (remoteResult) return remoteResult;
  if (typeof proposalId !== 'string' || !proposalId.trim() ||
    !['accept', 'reject'].includes(decision)) {
    throw new TypeError('Quyết định rà soát kiến thức không hợp lệ.');
  }
  // [SQLITE] Primary review resolution; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteResolveKnowledgeReviewProposal(sqliteDb, proposalId, decision);
}

export async function deleteKnowledgeRecord(id: string, { source = 'learned' }: { source?: string } = {}) {
  const remoteResult = invokeKnowledge('deleteKnowledgeRecord', [id, { source }]);
  if (remoteResult) return remoteResult;
  if (typeof id !== 'string' || !id.trim()) {
    throw new TypeError('ID kiến thức cần xóa không hợp lệ.');
  }
  assertKnowledgeSource(source);
  // [SQLITE] Primary record delete; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteDeleteKnowledgeRecord(sqliteDb, source, id);
}

export async function replaceKnowledgeSource(source: string, records: unknown[]) {
  const remoteResult = invokeKnowledge('replaceKnowledgeSource', [source, records]);
  if (remoteResult) return remoteResult;
  assertKnowledgeSource(source);
  if (!Array.isArray(records)) {
    throw new TypeError('Danh sách kiến thức phải là một mảng.');
  }

  const normalized = records.map((record) => normalizeKnowledgeRecord(record as KnowledgeRecord, source));
  const ids = new Set();
  for (const record of normalized) {
    if (ids.has(record.id)) throw new Error(`ID bị trùng trong nguồn ${source}: ${record.id}.`);
    ids.add(record.id);
  }

  // [SQLITE] Primary source replacement; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteReplaceKnowledgeSource(sqliteDb, source, normalized, { prenormalized: true });
}

export async function replaceKnowledgePack(packId: string, records: unknown[]) {
  const remoteResult = invokeKnowledge('replaceKnowledgePack', [packId, records]);
  if (remoteResult) return remoteResult;
  if (typeof packId !== 'string' || !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(packId)) {
    throw new Error('Mã gói kiến thức không hợp lệ.');
  }
  if (!Array.isArray(records)) {
    throw new TypeError('Danh sách bản ghi trong gói phải là một mảng.');
  }

  const normalized = records.map((record) =>
    normalizeKnowledgeRecord({ ...(record as KnowledgeRecord), packId }, 'pack')
  );
  const ids = new Set();
  for (const record of normalized) {
    if (ids.has(record.id)) throw new Error(`ID bị trùng trong gói kiến thức: ${record.id}.`);
    ids.add(record.id);
  }

  // [SQLITE] Primary pack replacement; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteReplaceKnowledgePack(sqliteDb, packId, normalized, { prenormalized: true });
}

export async function removeKnowledgePack(packId: string) {
  const remoteResult = invokeKnowledge('removeKnowledgePack', [packId]);
  if (remoteResult) return remoteResult;
  if (typeof packId !== 'string' || !packId.trim()) return false;
  // [SQLITE] Primary pack removal; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteRemoveKnowledgePack(sqliteDb, packId);
}

/**
 * @param {string} query
 * @param {{ limitPerTerm?: number, maxCandidates?: number, maxIndexedTerms?: number, source?: 'bundled' | 'custom' | 'learned' | 'pack' | null }} [options]
 */
export async function searchKnowledgeCandidates(query: string, options: {
  limitPerTerm?: number;
  maxCandidates?: number;
  maxIndexedTerms?: number;
  source?: string | null;
} = {}): Promise<GenerationKnowledgeRecord[]> {
  const {
    limitPerTerm = MAX_SEARCH_CANDIDATES_PER_TERM,
    maxCandidates = 1200,
    maxIndexedTerms = 6,
    source = null,
  } = options;
  const remoteResult = invokeKnowledge('searchKnowledgeCandidates', [query, {
    limitPerTerm,
    maxCandidates,
    maxIndexedTerms,
    source,
  }]);
  if (remoteResult) return remoteResult;
  const normalizedQuery = normalizeText(query);
  if (!normalizedQuery) return [];
  if (source !== null) assertKnowledgeSource(source);
  if (!Number.isInteger(limitPerTerm) || limitPerTerm < 1 || limitPerTerm > 5000 ||
    !Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 10000 ||
    !Number.isInteger(maxIndexedTerms) || maxIndexedTerms < 1 || maxIndexedTerms > 12) {
    throw new RangeError('Giới hạn tìm kiếm không hợp lệ.');
  }

  // [SQLITE] Primary candidate search when SQLite owns the active generation.
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteSearchCandidates(sqliteTarget.db, sqliteTarget.generationId, query, {
    limitPerTerm,
    maxCandidates,
    maxIndexedTerms,
    source,
  });
}

/**
 * @param {string} query
 * @param {{ source?: 'bundled' | 'custom' | 'learned' | 'pack' | null, limit?: number, candidateLimit?: number, minScore?: number }} [options]
 */
export async function searchPretrainedKnowledgeVectors(query: string, {
  source = null,
  limit = 20,
  candidateLimit = 500,
  minScore = 0.05,
}: {
  source?: string | null;
  limit?: number;
  candidateLimit?: number;
  minScore?: number;
} = {}) {
  const remoteResult = invokeKnowledge('searchPretrainedKnowledgeVectors', [query, {
    source,
    limit,
    candidateLimit,
    minScore,
  }]);
  if (remoteResult) return remoteResult;
  if (typeof query !== 'string' || !query.trim()) return null;
  if (source !== null) assertKnowledgeSource(source);
  if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
    !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
    typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
    throw new RangeError('Tham số Vector Search không hợp lệ.');
  }

  // [SQLITE] Primary pretrained vector search when SQLite owns the store;
  // falls back to the IDB repo otherwise. Errors propagate (returns null only
  // for "no matches"), matching the repository contract.
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteSearchPretrainedKnowledgeVectors(sqliteTarget.db, sqliteTarget.generationId, query, {
    source,
    limit,
    candidateLimit,
    minScore,
  });
}

/**
 * @param {string} query
 * @param {{ source?: 'bundled' | 'custom' | 'learned' | 'pack' | null, limit?: number, candidateLimit?: number, minScore?: number }} [options]
 */
export async function searchKnowledgeVectors(query: string, {
  source = null,
  limit = 20,
  candidateLimit = 500,
  minScore = 0.05,
}: {
  source?: string | null;
  limit?: number;
  candidateLimit?: number;
  minScore?: number;
} = {}) {
  const remoteResult = invokeKnowledge('searchKnowledgeVectors', [query, {
    source,
    limit,
    candidateLimit,
    minScore,
  }]);
  if (remoteResult) return remoteResult;
  if (typeof query !== 'string' || !query.trim()) return [];
  if (source !== null) assertKnowledgeSource(source);
  if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
    !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
    typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
    throw new RangeError('Tham số Vector Search không hợp lệ.');
  }

  // [SQLITE] Primary combined vector search when SQLite owns the store;
  // storage errors propagate to the caller.
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteSearchKnowledgeVectors(sqliteTarget.db, sqliteTarget.generationId, query, {
    source,
    limit,
    candidateLimit,
    minScore,
  });
}

export async function rebuildPretrainedEmbeddingIndex({
  batchSize = 32,
  onProgress,
}: {
  batchSize?: number;
  onProgress?: ProgressCallback;
} = {}) {
  const remoteResult = invokeKnowledge('rebuildPretrainedEmbeddingIndex', [{ batchSize, onProgress }]);
  if (remoteResult) return remoteResult;
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 128) {
    throw new RangeError('Kích thước lô embedding phải từ 1 đến 128.');
  }
  // [SQLITE] Primary embedding rebuild; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteRebuildPretrainedEmbeddingIndex(sqliteDb, { batchSize, onProgress });
}

export async function clearPretrainedEmbeddingIndex({
  batchSize = KNOWLEDGE_BATCH_SIZE,
  onProgress,
}: {
  batchSize?: number;
  onProgress?: ProgressCallback;
} = {}) {
  const remoteResult = invokeKnowledge('clearPretrainedEmbeddingIndex', [{ batchSize, onProgress }]);
  if (remoteResult) return remoteResult;
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
    throw new RangeError('Kích thước lô xóa embedding phải từ 1 đến 1000.');
  }
  // [SQLITE] Primary embedding clear; sqlite fns self-ensure the active generation.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return sqliteClearPretrainedEmbeddingIndex(sqliteDb, { batchSize, onProgress });
}

export async function searchKnowledgeHybridCandidates(
  query: string,
  options: HybridSearchOptions = {},
): Promise<GenerationKnowledgeRecord[]> {
  const remoteResult = invokeKnowledge('searchKnowledgeHybridCandidates', [query, options]);
  if (remoteResult) return remoteResult;
  // [SQLITE] Primary hybrid search when SQLite owns the active generation.
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteSearchHybridCandidates(sqliteTarget.db, sqliteTarget.generationId, query, options);
}

/**
 * @param {{
 *   source?: 'bundled' | 'custom' | 'learned' | 'pack',
 *   afterId?: string | null,
 *   limit?: number,
 *   query?: string,
 *   categoryId?: string,
 *   expectedGenerationId?: string | null,
 *   expectedPointerRevision?: number | null,
 * }} [options]
 */
export async function getKnowledgePage({
  source = 'learned',
  afterId = null,
  limit = 50,
  query = '',
  categoryId = '',
  expectedGenerationId = null,
  expectedPointerRevision = null,
}: {
  source?: string;
  afterId?: string | null;
  limit?: number;
  query?: string;
  categoryId?: string;
  expectedGenerationId?: string | null;
  expectedPointerRevision?: number | null;
} = {}): Promise<{ records: GenerationKnowledgeRecord[]; hasMore: boolean; nextCursor: string | null }> {
  const remoteResult = invokeKnowledge('getKnowledgePage', [{
    source,
    afterId,
    limit,
    query,
    categoryId,
    expectedGenerationId,
    expectedPointerRevision,
  }]);
  if (remoteResult) return remoteResult;
  assertKnowledgeSource(source);
  if (afterId !== null && (typeof afterId !== 'string' || !afterId.trim())) {
    throw new TypeError('Con trỏ phân trang không hợp lệ.');
  }
  if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
    throw new RangeError('Kích thước trang phải từ 1 đến 200.');
  }
  const normalizedCategory = normalizeCategoryFilter(categoryId);

  // [SQLITE] Primary page read when SQLite owns the active generation.
  const sqliteTarget = await resolveSqliteReadDb({ expectedGenerationId, expectedPointerRevision });
  return sqliteGetPage(sqliteTarget.db, sqliteTarget.generationId, {
    source,
    afterId,
    limit,
    query,
    ...(normalizedCategory ? { categoryId: normalizedCategory } : {}),
  });
}

export async function listKnowledgeRecords({
  source = 'learned',
  offset = 0,
  limit = 50,
  query = '',
}: {
  source?: string;
  offset?: number;
  limit?: number;
  query?: string;
} = {}) {
  const remoteResult = invokeKnowledge('listKnowledgeRecords', [{ source, offset, limit, query }]);
  if (remoteResult) return remoteResult;
  assertKnowledgeSource(source);
  if (!Number.isInteger(offset) || offset < 0 ||
    !Number.isInteger(limit) || limit < 1 || limit > 200) {
    throw new RangeError('Phân trang yêu cầu offset không âm và limit từ 1 đến 200.');
  }

  // [SQLITE] Primary offset list when SQLite owns the active generation.
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteListRecords(sqliteTarget.db, sqliteTarget.generationId, { source, offset, limit, query });
}

/**
 * @param {'bundled' | 'custom' | 'learned' | 'pack' | null} [source]
 */
export async function countKnowledgeRecords(source: string | null = null) {
  const remoteResult = invokeKnowledge('countKnowledgeRecords', [source]);
  if (remoteResult) return remoteResult;
  if (source !== null) assertKnowledgeSource(source);
  // [SQLITE] Primary count when SQLite owns the active generation.
  const sqliteTarget = await resolveSqliteReadDb();
  return sqliteCountRecords(sqliteTarget.db, sqliteTarget.generationId, source);
}

export async function getGenerationCutoverConfig(databaseArg: SqliteDatabase | null = null) {
  const remoteResult = invokeKnowledge('getGenerationCutoverConfig', [null]);
  if (remoteResult) return remoteResult;
  // [SQLITE] Mirror the open-time bootstrap: ensure gen-initial exists so
  // status/config readers observe an initialized generation mode.
  const sqliteDb = databaseArg ?? await resolveSqliteKnowledgeDb();
  sqliteEnsureActiveGeneration(sqliteDb);
  return sqliteReadCutoverConfig(sqliteDb);
}

/**
 * @param {{
 *   generationId?: string | null,
 *   verifyChecksum?: boolean,
 *   onProgress?: (progress: Record<string, unknown>) => void | Promise<void>,
 * }} [options]
 */
export async function enableGenerationCutover({
  generationId = null,
  verifyChecksum = true,
  onProgress,
}: {
  generationId?: string | null;
  verifyChecksum?: boolean;
  onProgress?: ProgressCallback;
} = {}) {
  const remoteResult = invokeKnowledge('enableGenerationCutover', [{ generationId, verifyChecksum, onProgress }]);
  if (remoteResult) return remoteResult;
  // [SQLITE] Bootstrap gen-initial on a fresh store so cutover always has an
  // active snapshot to clone, mirroring the retired open-time initialization.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  sqliteEnsureActiveGeneration(sqliteDb);
  return enableGenerationCutoverSqlite(sqliteDb, {
    generationId,
    verifyChecksum,
    onProgress,
  });
}

/**
 * @param {string | null} [targetGenerationId]
 */
export async function rollbackActiveGeneration(targetGenerationId: string | null = null) {
  const remoteResult = invokeKnowledge('rollbackActiveGeneration', [targetGenerationId]);
  if (remoteResult) return remoteResult;
  // [SQLITE] Primary rollback when SQLite owns the knowledge store.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  const manifests = sqliteListGenerations(sqliteDb);
  const target = targetGenerationId
    ? manifests.find((manifest) => manifest.generationId === targetGenerationId)
    : manifests
        .filter((manifest) => manifest.state === 'retained')
        .sort((left, right) =>
          String(right.retainedAt || right.activatedAt || right.createdAt || '').localeCompare(
            String(left.retainedAt || left.activatedAt || left.createdAt || '')
          )
        )[0];
  if (!target || target.state !== 'retained') {
    throw new Error('Không có generation dự phòng ở trạng thái retained để rollback.');
  }
  const health = sqliteVerifyGeneration(sqliteDb, target.generationId, { verifyChecksum: true });
  if (!health.ok) {
    throw new Error(`Generation rollback "${target.generationId}" không hợp lệ: ${health.reason}.`);
  }
  const timestamp = new Date().toISOString();
  const switched = switchActiveGenerationSqlite(sqliteDb, target.generationId, {
    timestamp,
    requiredState: 'retained',
    disallowCurrentTarget: true,
    cutover: { reason: 'generation-rollback' },
    rollback: true,
    abortMessage: 'Generation rollback was aborted.',
  });
  emitGenerationBroadcast({
    type: 'active-generation-changed',
    ...switched.pointer,
    rollback: true,
  });
  if (switched.cutover) {
    emitGenerationBroadcast({ type: 'generation-cutover-changed', ...switched.cutover });
  }
  const cutover = sqliteReadCutoverConfig(sqliteDb);
  return { activeGenerationId: target.generationId, pointer: switched.pointer, cutover, health };
}

export async function getGenerationCutoverStatus({ verifyChecksum = false }: { verifyChecksum?: boolean } = {}) {
  const remoteResult = invokeKnowledge('getGenerationCutoverStatus', [{ verifyChecksum }]);
  if (remoteResult) return remoteResult;
  // [SQLITE] Primary status when SQLite owns the knowledge store.
  const sqliteDb = await resolveSqliteKnowledgeDb();
  // [SQLITE] Mirror the IDB open-time bootstrap so a fresh store reports a
  // healthy active generation instead of an empty pointer.
  sqliteEnsureActiveGeneration(sqliteDb);
  const pointer = sqliteReadActivePointer(sqliteDb);
  const manifests = sqliteListGenerations(sqliteDb);
  const activeHealth = pointer?.generationId
    ? sqliteVerifyGeneration(sqliteDb, pointer.generationId, { verifyChecksum })
    : null;
  return {
    cutover: sqliteReadCutoverConfig(sqliteDb),
    pointer,
    manifests,
    activeHealth,
  };
}

export async function deleteKnowledgeDatabase() {
  const remoteResult = invokeKnowledge('deleteKnowledgeDatabase', []);
  if (remoteResult) return remoteResult;
  closeGenerationBroadcastListener();
  databasePromise = undefined;
  // [SQLITE] Purge the SQLite store when it is initialized, then drop the
  // cached handle so the next open starts from a clean database.
  const sqliteDb = await initSqliteKnowledgeDb();
  if (sqliteDb) {
    try {
      sqlitePurgeAllData(sqliteDb);
    } finally {
      await closeSqliteKnowledgeDb();
    }
  }
}

// ---- Source-scoped repository helpers (merged from repositories.js) ----

function getAllKnowledgeRecords(source: string, pageSize: number) {
  return collectPaginatedRecords((afterId: string | null) => getKnowledgePage({
    source,
    afterId,
    limit: pageSize,
  }));
}

const CUSTOM_PAGE_SIZE = 200;
const LEARNED_PAGE_SIZE = 200;

export async function getCustomKnowledgeCount() {
  return countKnowledgeRecords('custom');
}

export async function getCustomKnowledgePage({
  afterId = null,
  limit = CUSTOM_PAGE_SIZE,
  query = '',
}: {
  afterId?: string | null;
  limit?: number;
  query?: string;
} = {}) {
  return getKnowledgePage({
    source: 'custom',
    afterId,
    limit,
    query,
  });
}

export async function getAllCustomKnowledge() {
  return getAllKnowledgeRecords('custom', CUSTOM_PAGE_SIZE);
}

export async function replaceAllCustomKnowledge(entries: KnowledgeRecord[]) {
  if (!Array.isArray(entries)) {
    throw new TypeError('Danh sách kiến thức tùy chỉnh phải là một mảng.');
  }
  return replaceKnowledgeSource('custom', entries);
}

export async function getLearnedKnowledgeCount() {
  return countKnowledgeRecords('learned');
}

export async function getLearnedKnowledgePage({
  afterId = null,
  limit = LEARNED_PAGE_SIZE,
  query = '',
  categoryId = '',
}: {
  afterId?: string | null;
  limit?: number;
  query?: string;
  categoryId?: string;
} = {}) {
  const normalizedCategory = normalizeCategoryFilter(categoryId);
  return getKnowledgePage({
    source: 'learned',
    afterId,
    limit,
    query,
    ...(normalizedCategory ? { categoryId: normalizedCategory } : {}),
  });
}

const BROWSER_SOURCES = ['learned', 'custom', 'pack', 'bundled'];

function parseBrowserCursor(afterId: string | null): { sourceIndex: number; cursor: string | null } {
  if (typeof afterId !== 'string' || !afterId.startsWith('all:')) {
    return { sourceIndex: 0, cursor: null };
  }
  const secondColon = afterId.indexOf(':', 4);
  if (secondColon === -1) return { sourceIndex: 0, cursor: null };
  const sourceIndex = Number(afterId.slice(4, secondColon));
  const cursor = afterId.slice(secondColon + 1) || null;
  if (!Number.isInteger(sourceIndex) || sourceIndex < 0 || sourceIndex >= BROWSER_SOURCES.length) {
    return { sourceIndex: 0, cursor: null };
  }
  return { sourceIndex, cursor };
}

/**
 * @param {{
 *   source?: 'all' | 'bundled' | 'custom' | 'learned' | 'pack',
 *   afterId?: string | null,
 *   limit?: number,
 *   query?: string,
 *   categoryId?: string,
 * }} [options]
 */
export async function getKnowledgeBrowserPage({
  source = 'learned',
  afterId = null,
  limit = 50,
  query = '',
  categoryId = '',
}: {
  source?: string;
  afterId?: string | null;
  limit?: number;
  query?: string;
  categoryId?: string;
} = {}) {
  const normalizedCategory = normalizeCategoryFilter(categoryId);
  const categoryOption = normalizedCategory
    ? { categoryId: normalizedCategory }
    : {};

  if (!Number.isInteger(limit) || limit <= 0) {
    throw new RangeError('Limit phải là số nguyên dương.');
  }

  if (source !== 'all') {
    return getKnowledgePage({
      source,
      afterId,
      limit,
      query,
      ...categoryOption,
    });
  }

  const parsed = parseBrowserCursor(afterId);
  let sourceIndex = parsed.sourceIndex;
  let cursor = parsed.cursor;

  const records: GenerationKnowledgeRecord[] = [];
  let nextCursor: string | null = null;
  let hasMore = false;

  while (
    sourceIndex < BROWSER_SOURCES.length &&
    records.length < limit
  ) {
    const activeSource = BROWSER_SOURCES[sourceIndex];
    const remaining = limit - records.length;

    const page = await getKnowledgePage({
      source: activeSource,
      afterId: cursor,
      limit: remaining,
      query,
      ...categoryOption,
    });

    records.push(...page.records);

    // Vẫn còn dữ liệu trong source hiện tại.
    if (page.hasMore) {
      if (!page.nextCursor) {
        throw new Error(
          `Source "${activeSource}" báo hasMore nhưng thiếu nextCursor.`
        );
      }

      nextCursor = `all:${sourceIndex}:${page.nextCursor}`;
      hasMore = true;
      break;
    }

    // Source hiện tại đã hoàn tất.
    sourceIndex += 1;
    cursor = null;

    if (records.length >= limit) {
      // Tìm source tiếp theo thực sự có dữ liệu.
      while (sourceIndex < BROWSER_SOURCES.length) {
        const probe = await getKnowledgePage({
          source: BROWSER_SOURCES[sourceIndex],
          afterId: null,
          limit: 1,
          query,
          ...categoryOption,
        });

        if (probe.records.length > 0) {
          hasMore = true;

          // Chuyển thẳng sang source tiếp theo.
          nextCursor = `all:${sourceIndex}:`;
          break;
        }

        sourceIndex += 1;
      }

      break;
    }
  }

  return {
    records,
    nextCursor,
    hasMore,
    limit,
  };
}

export async function getAllLearnedKnowledge(): Promise<GenerationKnowledgeRecord[]> {
  return getAllKnowledgeRecords('learned', LEARNED_PAGE_SIZE);
}

export async function getLearnedKnowledgeRecord(id: string) {
  const [record] = await getKnowledgeRecordsByIds([id], { source: 'learned' });
  return record;
}

export async function getLearnedKnowledgeCandidates(query: string) {
  return searchKnowledgeCandidates(query, { source: 'learned' });
}

export async function saveLearnedKnowledgeRecord(entry: KnowledgeRecord) {
  return putKnowledgeRecord(entry, { source: 'learned' });
}

export async function createLearnedKnowledgeReviewProposal({ recordId, proposedRecord, similarity }: {
  recordId: string;
  proposedRecord: KnowledgeRecord;
  similarity?: number | null;
}) {
  return createKnowledgeReviewProposal({
    recordId,
    source: 'learned',
    proposedRecord,
    similarity,
  });
}

export async function getPendingLearnedKnowledgeReviews() {
  return getKnowledgeReviewProposals({ status: 'pending_review' });
}

export async function resolveLearnedKnowledgeReview(proposalId: string, decision: string) {
  return resolveKnowledgeReviewProposal(proposalId, decision);
}

export async function getLearnedKnowledgeVersions(recordId: string) {
  return getKnowledgeVersions(recordId, { source: 'learned' });
}

export async function removeLearnedKnowledgeRecord(id: string) {
  return deleteKnowledgeRecord(id, { source: 'learned' });
}

export async function replaceAllLearnedKnowledge(entries: KnowledgeRecord[]) {
  if (!Array.isArray(entries)) {
    throw new TypeError('Danh sách kiến thức đã học phải là một mảng.');
  }
  return replaceKnowledgeSource('learned', entries);
}

// ---- Legacy write barrier helpers (remote-aware) ----

/**
 * Acquires the cross-tab legacy write barrier. On the browser main thread the
 * call is proxied to the SQLite worker; elsewhere it runs in-process.
 */
export async function acquireKnowledgeWriteBarrier({ leaseMs }: { leaseMs?: number } = {}) {
  const remote = invokeKnowledgeStore('acquireLegacyKnowledgeWriteBarrier', [{ leaseMs }]);
  if (remote) return remote;
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return acquireLegacyKnowledgeWriteBarrier(sqliteDb, { leaseMs });
}

export async function renewKnowledgeWriteBarrier(token: WriteBarrierToken) {
  const remote = invokeKnowledgeStore('renewLegacyKnowledgeWriteBarrier', [token]);
  if (remote) return remote;
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return renewLegacyKnowledgeWriteBarrier(sqliteDb, token);
}

export async function releaseKnowledgeWriteBarrier(token: WriteBarrierToken) {
  const remote = invokeKnowledgeStore('releaseLegacyKnowledgeWriteBarrier', [token]);
  if (remote) return remote;
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return releaseLegacyKnowledgeWriteBarrier(sqliteDb, token);
}
