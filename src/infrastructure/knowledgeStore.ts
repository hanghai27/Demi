import {
  KNOWLEDGE_SOURCES,
  MAX_KNOWLEDGE_BATCH_SIZE,
  assertValidKnowledgeSource,
  canonicalizeValue,
  collectUniqueApprovedRecords,
  createRecordVersionSnapshot,
  createUniqueId,
  getNextMonotonicVersionTimestamp,
  getRecordEmbeddingInput,
  hasValidKnowledgeHistoryEntries,
  matchesRecordCategory,
  matchesRecordSearchQuery,
  mergeHybridRankedCandidates,
  mergePretrainedEmbeddingSnapshot,
  normalizeCategoryFilter,
  normalizeKnowledgeRecordBase,
  normalizeSearchText,
  normalizeText,
  rankLexicalCandidates,
  rankVectorMatches,
  resolveRecordConflictPolicy,
  selectRarestKeys,
  getWasmBackupReconcileEngine,
  getWasmStorageOpsEngine,
  sha256Hex,
  uniqueTrimmedStrings,
  validateBatchSize,
  type KnowledgeSource,
  collectPaginatedRecords,
  asUnknownRecord,
  createKnowledgeSignature,
  formatErrorMessage,
  formatLocaleCount,
  isValidReviewProposal,
  isValidVersionRecord,
  validateReplaceSources,
  CHAT_STORAGE_KEY,
  CUSTOM_KNOWLEDGE_BASE_KEY,
  CUSTOM_KNOWLEDGE_KEY,
  captureLocalBackupSnapshot,
  createFullBackup,
  downloadJsonFileAsync,
  LEARNED_KEY,
  loadChatHistory,
  parseFullBackup,
  restoreFullBackup,
  restoreLocalBackupSnapshot,
  UNKNOWN_QUESTIONS_KEY,
  type StorageLike,
  MAX_KNOWLEDGE_PACK_BYTES,
} from '../utils/coreUtils.ts';
import {
  cosineSimilarity,
  cosineQuantizedEmbedding,
  embedTextOffline,
  embedTextsPretrained,
  getOfflineVectorKeys,
  PRETRAINED_EMBEDDING_DIMENSIONS,
  PRETRAINED_EMBEDDING_VERSION,
  pretrainedEmbeddingKeys,
  quantizePretrainedEmbedding,
} from '../engines/engines.ts';
import { loadDemiWasm, type DemiHnswIndexHandle } from '../bindings/demiWasm.ts';

// === Section 1: SQLite Generation Indexing & Remote RPC ===
export { createUniqueId, sha256Hex, type KnowledgeSource };
// Shared quota, SQLite transaction, multi-tab write-barrier and embedding-cache primitives.
export const LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY = 'knowledge:legacy-write-barrier-v1';
const DEFAULT_BARRIER_LEASE_MS = 10 * 60 * 1000;
export const GENERATION_CUTOVER_KEY = 'knowledge:generation-cutover-v1';
export const GENERATION_CLEANUP_PREFIX = 'knowledge:generation-cleanup:';

const RESERVED_EXACT_METADATA_KEYS = new Set([
  LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY,
  GENERATION_CUTOVER_KEY,
  'knowledge:active-generation',
]);

const RESERVED_PREFIX_METADATA_KEYS = [
  GENERATION_CLEANUP_PREFIX,
  'knowledge:generation-cutover:',
  'restore:',
];

export type KnowledgeRecordInput = Record<string, unknown>;

export interface GenerationKnowledgeRecord extends KnowledgeRecordInput {
  id: string;
  source: string;
  generationId?: string;
  question: string;
  answer: string;
  keywords?: string[];
  aliases?: string[];
  normalizedQuestion?: string;
  normalizedAliases?: string[];
  tokens?: string[];
  sourceTokenIds?: string[];
  vectorKeys: string[];
  pretrainedVectorKeys?: string[];
  pretrainedEmbedding?: Int8Array;
  pretrainedEmbeddingVersion?: number;
  status?: string;
  categoryId?: string;
  packId?: string | null;
  locale?: string;
  trustLevel?: string;
  createdAt?: string;
  updatedAt?: string;
  verified?: boolean;
  conflictResolution?: unknown;
}

export interface GenerationVersionRecord extends KnowledgeRecordInput {
  generationId: string;
  source: string;
  recordId: string;
  versionId: string;
  content: GenerationKnowledgeRecord;
  basedOnVersionId?: string;
  createdAt?: string;
  recordedAt: string;
  status: string;
}

export interface GenerationReviewProposal extends KnowledgeRecordInput {
  generationId: string;
  proposalId: string;
  source: string;
  recordId: string;
  originalRecord?: GenerationKnowledgeRecord;
  proposedRecord?: KnowledgeRecordInput;
  basedOnVersionId?: string;
  similarity?: number | null;
  status: string;
  createdAt?: string;
  reviewedAt?: string;
}

type GenerationManifestState =
  | 'building'
  | 'validating'
  | 'ready'
  | 'active'
  | 'retained'
  | 'deleting';

export interface GenerationManifest extends KnowledgeRecordInput {
  generationId: string;
  parentGenerationId?: string | null;
  state: GenerationManifestState;
  reason?: string;
  schemaVersion?: number;
  createdAt?: string;
  updatedAt?: string;
  activatedAt?: string;
  retainedAt?: string;
  recordCount?: number;
  versionCount?: number;
  reviewCount?: number;
  sourceCounts?: Record<string, number>;
  checksum?: string | null;
  validatedAt?: string;
  liveMutated?: boolean;
}

export interface ActiveGenerationPointer extends KnowledgeRecordInput {
  key: string;
  generationId: string;
  revision: number;
  updatedAt: string;
}

interface MetadataPut {
  key: string;
  value: unknown;
}

interface LegacyWriteBarrier {
  ownerId?: unknown;
  acquiredAt?: unknown;
  renewedAt?: unknown;
  expiresAt?: unknown;
}

export interface WriteBarrierToken {
  ownerId: string;
  leaseMs: number;
}

interface PretrainedEmbeddingMetadata extends KnowledgeRecordInput {
  ready?: boolean;
  indexed?: number;
}

interface GenerationIndexPosting {
  generationId: string;
  value: string;
  source: string;
  recordId: string;
  key: [string, string, string, string];
  recordKey: [string, string, string];
}

type GenerationIndexRows = Record<string, GenerationIndexPosting[]>;

export interface KnowledgeSearchResult {
  record: GenerationKnowledgeRecord;
  score: number;
  retrievalBackend?: 'rust-hnsw' | 'sqlite-posting' | 'demf-v2';
}

interface GenerationWriteProgress {
  written: number;
  skipped: number;
  total: number;
  batchesCompleted: number;
  nextOffset: number;
}

type GenerationProgressCallback = (progress: GenerationWriteProgress) => void | Promise<void>;

interface PutRecordsOptions {
  source?: string;
  batchSize?: number;
  conflictPolicy?: string;
  respectVerified?: boolean;
  onProgress?: GenerationProgressCallback;
  prenormalized?: boolean;
}

interface CandidateSearchOptions {
  limitPerTerm?: number;
  maxCandidates?: number;
  maxIndexedTerms?: number;
  source?: string | null;
}

interface VectorSearchOptions {
  source?: string | null;
  limit?: number;
  candidateLimit?: number;
  minScore?: number;
}

export interface HybridSearchOptions extends CandidateSearchOptions, VectorSearchOptions {
  pretrainedQueryVector?: Float32Array | null;
}

interface EmbeddingIndexProgress {
  processed: number;
  total: number;
  skipped?: number;
}

type EmbeddingIndexProgressCallback = (
  progress: EmbeddingIndexProgress
) => void | Promise<void>;

interface RebuildPretrainedEmbeddingOptions {
  batchSize?: number;
  onProgress?: EmbeddingIndexProgressCallback;
}

interface ClearPretrainedEmbeddingOptions {
  batchSize?: number;
  onProgress?: EmbeddingIndexProgressCallback;
}

interface GetPageOptions {
  source?: string;
  afterId?: string | null;
  limit?: number;
  approvedOnly?: boolean;
  query?: string;
  categoryId?: string;
}

interface ListRecordsOptions {
  source?: string;
  offset?: number;
  limit?: number;
  approvedOnly?: boolean;
  query?: string;
}

interface CreateReviewProposalOptions {
  recordId: string;
  source?: string;
  proposedRecord: KnowledgeRecordInput;
  similarity?: number | null;
}

interface KnowledgeHistoryInput {
  versions?: KnowledgeRecordInput[];
  reviews?: KnowledgeRecordInput[];
}

type ReviewResolution =
  | { status: 'stale' }
  | { status: 'accepted'; record: GenerationKnowledgeRecord };

interface PretrainedHnswCacheEntry {
  index: DemiHnswIndexHandle;
  keyToRecord: Map<number, { id: string; source: string }>;
  generationId: string;
}

export const pretrainedHnswIndexCache = new Map<string, PretrainedHnswCacheEntry>();

function disposePretrainedHnswIndexCache(generationId?: string): void {
  for (const [key, cached] of pretrainedHnswIndexCache) {
    if (generationId && cached.generationId !== generationId) continue;
    cached.index.free();
    pretrainedHnswIndexCache.delete(key);
  }
}

export function isReservedKnowledgeMetadataKey(key: unknown) {
  if (typeof key !== 'string') return false;
  if (RESERVED_EXACT_METADATA_KEYS.has(key)) return true;
  return RESERVED_PREFIX_METADATA_KEYS.some((prefix) => key.startsWith(prefix));
}

export async function checkStorageQuotaForBytes(
  requiredBytes: number = 0,
  { safetyFactor = 1.1 }: { safetyFactor?: number } = {},
) {
  const estimate = await globalThis.navigator?.storage?.estimate?.().catch(() => null);
  const quota = typeof estimate?.quota === 'number' ? estimate.quota : NaN;
  const usage = typeof estimate?.usage === 'number' ? estimate.usage : NaN;
  if (!Number.isFinite(quota) || !Number.isFinite(usage)) {
    return { supported: false, quota: null, usage: null, available: null };
  }
  const available = Math.max(0, quota - usage);
  const needed = Math.ceil(Math.max(0, requiredBytes) * safetyFactor);
  if (needed > 0 && available < needed) {
    const error = new DOMException(
      `Không đủ dung lượng trình duyệt để sao lưu dữ liệu (${available} bytes khả dụng, cần ${needed} bytes).`,
      'QuotaExceededError',
    );
    Object.assign(error, { requiredBytes: needed, availableBytes: available });
    throw error;
  }
  return { supported: true, quota, usage, available };
}


function asWriteBarrier(value: unknown): LegacyWriteBarrier | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as LegacyWriteBarrier
    : null;
}

function isWriteBarrierActive(barrier: unknown, now = Date.now()) {
  const state = asWriteBarrier(barrier);
  return Boolean(state && (!Number.isFinite(state.expiresAt) || (state.expiresAt as number) > now));
}

export async function acquireLegacyKnowledgeWriteBarrier(
  database: SqliteDatabase,
  { leaseMs = DEFAULT_BARRIER_LEASE_MS }: { leaseMs?: number } = {},
) {
  if (!Number.isInteger(leaseMs) || leaseMs < 30_000 || leaseMs > 60 * 60 * 1000) throw new RangeError('leaseMs must be between 30 seconds and one hour.');
  const ownerId = createUniqueId('write-barrier');
  const sqliteDb = database || await requireSqliteKnowledgeDb('Knowledge storage is unavailable.');
  const acquiredAt = Date.now();
  sqliteTransaction(sqliteDb, () => {
    const current = sqliteGetMetadataValue(sqliteDb, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
    if (isWriteBarrierActive(current)) {
      throw new Error('Another knowledge operation already holds the write barrier.');
    }
    sqliteSetMetadataValue(sqliteDb, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, {
      ownerId, acquiredAt, renewedAt: acquiredAt, expiresAt: acquiredAt + leaseMs,
    });
  });
  return { ownerId, leaseMs };
}

export async function renewLegacyKnowledgeWriteBarrier(database: SqliteDatabase, token: WriteBarrierToken) {
  if (!token?.ownerId || !Number.isInteger(token.leaseMs)) throw new TypeError('A valid write barrier token is required.');
  const sqliteDb = database || await requireSqliteKnowledgeDb('Knowledge storage is unavailable.');
  sqliteTransaction(sqliteDb, () => {
    const current = asWriteBarrier(sqliteGetMetadataValue(sqliteDb, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY));
    if (!current || current.ownerId !== token.ownerId ||
      typeof current.expiresAt !== 'number' || current.expiresAt <= Date.now()) {
      throw new Error('Knowledge write barrier ownership was lost.');
    }
    const renewedAt = Date.now();
    sqliteSetMetadataValue(sqliteDb, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, {
      ...current, renewedAt, expiresAt: renewedAt + token.leaseMs,
    });
  });
  return true;
}

export async function releaseLegacyKnowledgeWriteBarrier(database: SqliteDatabase, token: WriteBarrierToken) {
  if (!token?.ownerId) return false;
  const sqliteDb = database || await initSqliteKnowledgeDb();
  if (!sqliteDb) return false;
  return sqliteTransaction(sqliteDb, () => {
    const current = asWriteBarrier(sqliteGetMetadataValue(sqliteDb, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY));
    if (!current || current.ownerId !== token.ownerId) return false;
    sqliteDeleteMetadataValue(sqliteDb, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
    return true;
  });
}

async function attachCachedPretrainedEmbeddings(
  records: GenerationKnowledgeRecord[],
  knownMetadata: PretrainedEmbeddingMetadata | null,
  getMetadataFn: () => Promise<PretrainedEmbeddingMetadata | null>,
  getEmbeddingInput: (record: GenerationKnowledgeRecord) => string,
  rawVectorsOut?: Map<string, Float32Array>,
) {
  try {
    if (!Array.isArray(records) || !records.length) return;
    const metadata = knownMetadata || await getMetadataFn?.();
    if (!metadata?.ready) return;
    const vectors = await embedTextsPretrained(records.map(getEmbeddingInput));
    if (!vectors) return;
    for (let index = 0; index < records.length; index += 1) {
      const vector = vectors[index];
      const record = records[index];
      record.pretrainedEmbedding = quantizePretrainedEmbedding(vector);
      record.pretrainedVectorKeys = pretrainedEmbeddingKeys(vector);
      record.pretrainedEmbeddingVersion = PRETRAINED_EMBEDDING_VERSION;
      if (rawVectorsOut && record.source && record.id) {
        rawVectorsOut.set(`${record.source}\0${record.id}`, vector);
      }
    }
  } catch {
    // Fallback cleanly to deterministic lexical/subword indexes if model cache is unavailable.
  }
}

async function attachCachedPretrainedEmbeddingsInBatches(
  records: GenerationKnowledgeRecord[],
  getMetadataFn: () => Promise<PretrainedEmbeddingMetadata | null>,
  getEmbeddingInput: (record: GenerationKnowledgeRecord) => string,
  batchSize = 16,
  rawVectorsOut?: Map<string, Float32Array>,
) {
  const metadata = await getMetadataFn?.();
  if (!metadata?.ready || !Array.isArray(records) || !records.length) return;
  for (let offset = 0; offset < records.length; offset += batchSize) {
    await attachCachedPretrainedEmbeddings(
      records.slice(offset, offset + batchSize),
      metadata,
      getMetadataFn,
      getEmbeddingInput,
      rawVectorsOut,
    );
  }
}


/**
 * Pure helpers and repositories for the generation-scoped SQLite store.
 */

const INDEX_FIELDS = Object.freeze({
  tokens: 'knowledgeTokenLookup',
  aliases: 'knowledgeAliasLookup',
  vectorKeys: 'knowledgeVectorLookup',
  pretrainedVectorKeys: 'knowledgePretrainedVectorLookup',
});

export function normalizeGenerationRecord(
  record: KnowledgeRecordInput,
  source: KnowledgeSource | string,
  fallbackId: unknown = undefined,
): GenerationKnowledgeRecord {
  const { normalized, aliases } = normalizeKnowledgeRecordBase(record, source, {
    fallbackId,
    messages: {
      invalidObject: 'Knowledge record must be an object.',
      emptyId: 'Knowledge record ID must contain 1–160 characters.',
      invalidId: 'Knowledge record ID must contain 1–160 characters.',
      invalidQuestion: (id) => `Knowledge record "${id}" requires a question up to 5,000 characters.`,
      invalidAnswer: (id) => `Knowledge record "${id}" requires an answer up to 100,000 characters.`,
    },
  }) as { normalized: GenerationKnowledgeRecord; aliases: string[] };

  return {
    ...normalized,
    vectorKeys: getOfflineVectorKeys([
      normalized.question,
      normalized.answer,
      ...aliases,
    ].join(' ')),
    ...(Array.isArray(record.pretrainedVectorKeys)
      ? { pretrainedVectorKeys: uniqueTrimmedStrings(record.pretrainedVectorKeys) }
      : {}),
    ...(record.pretrainedEmbedding ? { pretrainedEmbedding: record.pretrainedEmbedding as Int8Array } : {}),
    ...(record.pretrainedEmbeddingVersion !== undefined
      ? { pretrainedEmbeddingVersion: record.pretrainedEmbeddingVersion as number }
      : {}),
  };
}

function validateSqlitePutRecordsOptions(
  batchSize: number,
  conflictPolicy: string,
  onProgress: unknown,
) {
  validateBatchSize(batchSize, {
    min: 1,
    max: MAX_KNOWLEDGE_BATCH_SIZE,
    message: `batchSize must be between 1 and ${MAX_KNOWLEDGE_BATCH_SIZE}.`,
  });
  if (!['replace', 'skip'].includes(conflictPolicy)) {
    throw new Error('conflictPolicy must be "replace" or "skip".');
  }
  if (onProgress !== undefined && typeof onProgress !== 'function') {
    throw new TypeError('onProgress must be a function.');
  }
}

function requireNonEmptyString(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new TypeError(`${field} must be a non-empty string.`);
  }
  return value;
}

/**
 * Builds deterministic rows for the generation-owned inverted stores.
 *
 * Compound array keys preserve arbitrary Unicode and delimiter characters
 * without lossy string concatenation or URI-encoding conventions. Each store
 * also needs a non-unique `record` index on `recordKey` so updates can remove
 * all old postings for one record without scanning the whole generation.
 */
export function buildGenerationIndexRows(
  record: KnowledgeRecordInput,
  { generationId }: { generationId?: unknown } = {},
): GenerationIndexRows {
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('record must be an object.');
  }

  const generation = requireNonEmptyString(generationId, 'generationId');
  const source = requireNonEmptyString(record.source, 'record.source');
  const recordId = requireNonEmptyString(record.id, 'record.id');

  const values: Record<string, string[]> = {
    tokens: uniqueTrimmedStrings(record.tokens),
    aliases: uniqueTrimmedStrings(record.normalizedAliases),
    vectorKeys: uniqueTrimmedStrings(record.vectorKeys),
    pretrainedVectorKeys: uniqueTrimmedStrings(record.pretrainedVectorKeys),
  };

  return Object.fromEntries(Object.entries(INDEX_FIELDS).map(([field, store]) => [
    store,
    values[field].map((value) => ({
      generationId: generation,
      value,
      source,
      recordId,
      key: [generation, value, source, recordId] as [string, string, string, string],
      recordKey: [generation, source, recordId] as [string, string, string],
    })),
  ])) as GenerationIndexRows;
}

/**
 * Returns the exact key for the secondary `record` index used to delete all
 * derived rows for one record. Each inverted store must create that index on
 * `recordKey`; callers delete derived lookup rows for one record inside the
 * same SQLite transaction as canonical record replacement/deletion.
 */
export function getGenerationRecordIndexKey({
  generationId,
  source,
  recordId,
}: { generationId?: unknown; source?: unknown; recordId?: unknown } = {}): [string, string, string] {
  return [
    requireNonEmptyString(generationId, 'generationId'),
    requireNonEmptyString(source, 'source'),
    requireNonEmptyString(recordId, 'recordId'),
  ];
}

export const GENERATION_INDEX_STORES = INDEX_FIELDS;




function generationRecordSnapshot(record: unknown) {
  return createRecordVersionSnapshot(record, ['generationId']) as KnowledgeRecordInput;
}

function preserveEmbeddingIfUnchanged(
  current: GenerationKnowledgeRecord | null,
  next: GenerationKnowledgeRecord,
): GenerationKnowledgeRecord {
  if (next.pretrainedEmbedding) return next;
  if (!current?.pretrainedEmbedding) return next;
  if (getRecordEmbeddingInput(current) !== getRecordEmbeddingInput(next)) return next;
  return {
    ...next,
    pretrainedEmbedding: current.pretrainedEmbedding,
    pretrainedVectorKeys: current.pretrainedVectorKeys,
    pretrainedEmbeddingVersion: current.pretrainedEmbeddingVersion,
  };
}


export const GENERATION_ACTIVE_POINTER_KEY = 'knowledge:active-generation';



// ---------------------------------------------------------------------------
// [SQLITE] Primary persistence path backed by OPFS SQLite WASM (SAHPool VFS).
// Falls back to :memory: SQLite whenever OPFS /
// SharedArrayBuffer / sqlite-wasm are unavailable (Node tests, non-isolated
// contexts, older browsers). Module bootstrap is async; all other helpers in
// this section are synchronous except pretrained-embedding attachment.
// ---------------------------------------------------------------------------

const SQLITE_FILE_NAME = 'demi-knowledge.sqlite3';
const SQLITE_INITIAL_GENERATION_ID = 'gen-initial';
export const SQLITE_SCHEMA_VERSION = 14;
const SQLITE_HISTORY_PAGE_SIZE = 500;
const SQLITE_INT8_BLOB_TAG = '__demiInt8Array__';

type SqliteBindable = string | number | null | Uint8Array | Int8Array;

interface SqliteStatement {
  bind(values: SqliteBindable[]): SqliteStatement;
  step(): boolean;
  get(target: Record<string, unknown>): Record<string, unknown>;
  reset(): void;
  finalize(): void;
}

export interface SqliteDatabase {
  exec(sql: string): unknown;
  prepare(sql: string): SqliteStatement;
  close(): void;
  isOpen(): boolean;
}

interface SqliteActivePointer {
  generationId: string;
  revision: number;
  updatedAt?: string;
}

interface SqliteGenerationHealth {
  ok: boolean;
  generationId: string;
  state?: string;
  reason?: string;
  recordCount?: number;
  versionCount?: number;
  reviewCount?: number;
  sourceCounts?: Record<string, number>;
  liveMutated?: boolean;
  expected?: Record<string, number | undefined>;
  actual?: Record<string, unknown>;
}

interface SqlitePutRecordsOptions {
  source?: string;
  batchSize?: number;
  conflictPolicy?: string;
  respectVerified?: boolean;
  prenormalized?: boolean;
  onProgress?: GenerationProgressCallback;
  expectedPointerRevision?: number | null;
}

interface SqlitePutRecordsResult {
  written: number;
  skipped: number;
  batches: number;
}

interface SqliteCutoverOptions {
  generationId?: string | null;
  verifyChecksum?: boolean;
  onProgress?: (progress: Record<string, unknown>) => void | Promise<void>;
}

interface SqliteCutoverResult {
  cutover: Record<string, unknown>;
  pointer: ActiveGenerationPointer;
  health: SqliteGenerationHealth;
}

const SQLITE_LOOKUP_TABLES: Record<string, string> = Object.freeze({
  knowledgeTokenLookup: 'knowledge_token_lookup',
  knowledgeAliasLookup: 'knowledge_alias_lookup',
  knowledgeVectorLookup: 'knowledge_vector_lookup',
  knowledgePretrainedVectorLookup: 'knowledge_pretrained_vector_lookup',
});

const SQLITE_SECONDARY_INDEX_NAMES = [
  'idx_records_gen_source_id',
  'idx_records_gen_nq_source',
  'idx_versions_gen_record',
  'idx_reviews_gen_status',
] as const;

const SQLITE_SECONDARY_INDEXES_SQL = `
CREATE INDEX IF NOT EXISTS idx_records_gen_source_id ON knowledge_records(generationId, source, id);
CREATE INDEX IF NOT EXISTS idx_records_gen_nq_source ON knowledge_records(generationId, normalized_question, source);
CREATE INDEX IF NOT EXISTS idx_versions_gen_record ON knowledge_versions(generationId, source, recordId);
CREATE INDEX IF NOT EXISTS idx_reviews_gen_status ON knowledge_reviews(generationId, status);
`;

const SQLITE_SCHEMA_SQL = `
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=10000;
CREATE TABLE IF NOT EXISTS knowledge_generations(
  generationId TEXT PRIMARY KEY,
  parentGenerationId TEXT,
  state TEXT NOT NULL,
  reason TEXT,
  schemaVersion INTEGER,
  createdAt TEXT,
  updatedAt TEXT,
  activatedAt TEXT,
  retainedAt TEXT,
  recordCount INTEGER,
  versionCount INTEGER,
  reviewCount INTEGER,
  sourceCounts TEXT,
  checksum TEXT,
  validatedAt TEXT,
  liveMutated INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS knowledge_records(
  generationId TEXT NOT NULL,
  source TEXT NOT NULL,
  id TEXT NOT NULL,
  record TEXT NOT NULL,
  normalized_question TEXT,
  pretrained_embedding BLOB,
  PRIMARY KEY(generationId, source, id)
);
CREATE TABLE IF NOT EXISTS knowledge_token_lookup(
  generationId TEXT NOT NULL,
  value TEXT NOT NULL,
  source TEXT NOT NULL,
  recordId TEXT NOT NULL,
  PRIMARY KEY(generationId, value, source, recordId)
);
CREATE TABLE IF NOT EXISTS knowledge_alias_lookup(
  generationId TEXT NOT NULL,
  value TEXT NOT NULL,
  source TEXT NOT NULL,
  recordId TEXT NOT NULL,
  PRIMARY KEY(generationId, value, source, recordId)
);
CREATE TABLE IF NOT EXISTS knowledge_vector_lookup(
  generationId TEXT NOT NULL,
  value TEXT NOT NULL,
  source TEXT NOT NULL,
  recordId TEXT NOT NULL,
  PRIMARY KEY(generationId, value, source, recordId)
);
CREATE TABLE IF NOT EXISTS knowledge_pretrained_vector_lookup(
  generationId TEXT NOT NULL,
  value TEXT NOT NULL,
  source TEXT NOT NULL,
  recordId TEXT NOT NULL,
  PRIMARY KEY(generationId, value, source, recordId)
);
CREATE TABLE IF NOT EXISTS knowledge_versions(
  generationId TEXT NOT NULL,
  source TEXT NOT NULL,
  recordId TEXT NOT NULL,
  versionId TEXT NOT NULL,
  version TEXT NOT NULL,
  PRIMARY KEY(generationId, source, recordId, versionId)
);
CREATE TABLE IF NOT EXISTS knowledge_reviews(
  generationId TEXT NOT NULL,
  proposalId TEXT NOT NULL,
  status TEXT NOT NULL,
  proposal TEXT NOT NULL,
  PRIMARY KEY(generationId, proposalId)
);
CREATE TABLE IF NOT EXISTS metadata(
  key TEXT PRIMARY KEY,
  value TEXT,
  updatedAt TEXT
);
CREATE TABLE IF NOT EXISTS restore_staging(
  restoreId TEXT NOT NULL,
  source TEXT NOT NULL,
  id TEXT NOT NULL,
  record TEXT NOT NULL,
  PRIMARY KEY(restoreId, source, id)
);
${SQLITE_SECONDARY_INDEXES_SQL}`;

// [SQLITE] FTS5 (BM25) index over question/answer/keywords. Executed in a
// separate try/catch so builds without FTS5 still boot the relational schema.
const SQLITE_FTS_SQL = `
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
  generation_id UNINDEXED,
  source UNINDEXED,
  record_id UNINDEXED,
  question,
  answer,
  keywords,
  tokenize = 'unicode61'
);
`;

let sqliteKnowledgePromise: Promise<SqliteDatabase | null> | null = null;
let sqliteSynchronizationChannel: BroadcastChannel | null = null;
const sqliteRealmId = `${Date.now()}-${Math.random()}`;
const sqliteSnapshotTransfers = new Map<string, {
  db: SqliteDatabase;
  ownerId: string | null;
  received: number;
  total: number | null;
  importTail: Promise<void>;
  timeout: ReturnType<typeof setTimeout>;
  finish: (synced: boolean) => void;
}>();

const SQLITE_MEMORY_FILE_NAME = ':memory:';
const SQLITE_OPFS_LOCK_NAME = 'demi-opfs-sqlite-lock';
const SQLITE_OPFS_LOCK_RETRY_MS = 500;
const SQLITE_MEMORY_SYNC_TIMEOUT_MS = 15_000;
let sqliteKnowledgeUsesOpfs = false;

type OpfsLockResult = { db: SqliteDatabase } | { busy: true } | { error: unknown };

export async function openSqliteDatabaseWithOpfsLock(
  openDatabase: () => Promise<SqliteDatabase>,
  lockManager: Pick<LockManager, 'request'> | null =
    typeof navigator === 'undefined' ? null : navigator.locks,
): Promise<SqliteDatabase | null> {
  if (!lockManager) return null;

  for (let attempt = 0; attempt < 2; attempt += 1) {
    let settled = false;
    let resolveResult!: (result: OpfsLockResult) => void;
    const resultPromise = new Promise<OpfsLockResult>((resolve) => {
      resolveResult = resolve;
    });
    const settle = (result: OpfsLockResult) => {
      if (settled) return;
      settled = true;
      resolveResult(result);
    };
    const requestPromise = lockManager.request(
      SQLITE_OPFS_LOCK_NAME,
      { ifAvailable: true },
      async (lock) => {
        if (!lock) {
          settle({ busy: true });
          return;
        }
        let releaseLock!: () => void;
        const holdLock = new Promise<void>((resolve) => {
          releaseLock = resolve;
        });
        try {
          const db = await openDatabase();
          const close = db.close.bind(db);
          let closed = false;
          db.close = () => {
            if (closed) return;
            closed = true;
            try {
              close();
            } finally {
              releaseLock();
            }
          };
          settle({ db });
          await holdLock;
        } catch (error) {
          settle({ error });
        }
      },
    );
    void requestPromise.catch((error: unknown) => settle({ error }));

    const result = await resultPromise;
    if ('db' in result) return result.db;
    if ('error' in result) throw result.error;

    await requestPromise;
    if (attempt === 0) {
      await new Promise<void>((resolve) => setTimeout(resolve, SQLITE_OPFS_LOCK_RETRY_MS));
    }
  }
  return null;
}

/**
 * [SQLITE] Lazily boots the SQLite WASM engine.
 * - Browser (Dedicated Worker / top-level): `poolUtil.OpfsSAHPoolDb` (or `oo1.OpfsDb`)
 *   for persistent storage, falling back cleanly to `:memory:` when OPFS is
 *   unavailable or blocked (e.g., sandboxed/iframe preview or private browsing).
 * - Node.js / jsdom tests: `sqlite3.oo1.DB(':memory:')` on WASM linear memory.
 * Returns null only when the WASM module itself cannot be instantiated.
 */
export function initSqliteKnowledgeDb(): Promise<SqliteDatabase | null> {
  if (!sqliteKnowledgePromise) {
    const preferOpfs = isDedicatedWorkerScope() ||
      (typeof window !== 'undefined' && typeof window.Worker === 'function');
    sqliteKnowledgePromise = (async () => {
      try {
        const sqlite3Init = (await import('@sqlite.org/sqlite-wasm')).default;
        const sqlite3 = await sqlite3Init();
        type SqliteDbCtor = new (filename: string, flags?: string) => SqliteDatabase;
        const oo1 = sqlite3.oo1 as unknown as {
          DB?: SqliteDbCtor;
          OpfsSAHPoolDb?: SqliteDbCtor;
          OpfsDb?: SqliteDbCtor;
        };
        const openSchema = (db: SqliteDatabase): SqliteDatabase => {
          if (!sqliteTableExists(db, 'knowledge_records')) {
            try {
              db.exec('PRAGMA page_size=8192;');
            } catch {
              // page_size is best-effort on virtual filesystems.
            }
          }
          db.exec(SQLITE_SCHEMA_SQL);
          // [SQLITE] Additive migration for databases created before the
          // normalized_question column existed; backfill from the JSON payload.
          try {
            db.exec('ALTER TABLE knowledge_records ADD COLUMN normalized_question TEXT');
          } catch {
            // Column already present.
          }
          try {
            db.exec(
              "UPDATE knowledge_records SET normalized_question = json_extract(record, '$.normalizedQuestion') WHERE normalized_question IS NULL"
            );
          } catch {
            // json_extract unavailable or nothing to backfill.
          }
          try {
            db.exec('CREATE INDEX IF NOT EXISTS idx_records_gen_nq_source ON knowledge_records(generationId, normalized_question, source)');
          } catch {
            // Index creation is best-effort on legacy schemas.
          }
          try {
            db.exec(SQLITE_FTS_SQL);
          } catch {
            // FTS5 unavailable in this WASM build; lexical search degrades to
            // the token/alias posting tables.
          }
          return db;
        };
        const openMemoryDb = async (syncFromPrimary = false): Promise<SqliteDatabase | null> => {
          const MemoryDb = oo1.DB;
          if (typeof MemoryDb !== 'function') return null;
          sqliteKnowledgeUsesOpfs = false;
          const db = openSchema(new MemoryDb(SQLITE_MEMORY_FILE_NAME, 'c'));
          if (syncFromPrimary) {
            await synchronizeMemoryStoreFromPrimary(db);
          }
          return db;
        };
        if (!preferOpfs) {
          return openMemoryDb();
        }
        try {
          const db = await openSqliteDatabaseWithOpfsLock(async () => {
            const poolInstall = sqlite3.installOpfsSAHPoolVfs;
            if (typeof poolInstall !== 'function') {
              throw new Error('OPFS SQLite SAH pool VFS is unavailable in this browser.');
            }
            const poolResult = await poolInstall({ initialCapacity: 64 });
            const poolUtil = poolResult !== null && typeof poolResult === 'object'
              ? poolResult as { OpfsSAHPoolDb?: SqliteDbCtor }
              : null;
            const DbCtor = poolUtil?.OpfsSAHPoolDb ?? oo1.OpfsSAHPoolDb ?? oo1.OpfsDb;
            if (typeof DbCtor !== 'function') {
              throw new Error('OPFS SQLite database constructor is unavailable.');
            }
            const opened = openSchema(new DbCtor(SQLITE_FILE_NAME));
            sqliteKnowledgeUsesOpfs = true;
            ensureSqliteSynchronizationChannel();
            return opened;
          });
          if (db) return db;
          console.info(
            'Demi: không lấy được khóa độc quyền OPFS SQLite; chuyển sang :memory: và đồng bộ bản ghi qua BroadcastChannel.',
          );
          return openMemoryDb(true);
        } catch (error) {
          sqliteKnowledgeUsesOpfs = false;
          console.info(
            'Demi: OPFS SQLite không khả dụng; chuyển sang lưu trữ tạm thời (:memory:).',
            error,
          );
          return openMemoryDb(true);
        }
      } catch (error) {
        sqliteKnowledgePromise = null;
        console.warn('Demi: SQLite WASM không khả dụng.', error);
        return null;
      }
    })();
  }
  return sqliteKnowledgePromise;
}

export async function closeSqliteKnowledgeDb(): Promise<void> {
  const pending = sqliteKnowledgePromise;
  sqliteKnowledgePromise = null;
  databasePromise = undefined;
  try {
    const db = pending ? await pending : null;
    if (db?.isOpen()) db.close();
  } finally {
    sqliteKnowledgeUsesOpfs = false;
    closeSqliteSynchronizationChannel();
    closeGenerationBroadcastListener();
  }
}

export async function requireSqliteKnowledgeDb(
  unavailableMessage = 'Kho kiến thức không khả dụng trong môi trường này.',
): Promise<SqliteDatabase> {
  const db = await initSqliteKnowledgeDb();
  if (!db) throw new Error(unavailableMessage);
  return db;
}

function bytesToBase64(bytes: Uint8Array | Int8Array): string {
  let binary = '';
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    const length = Math.min(chunkSize, bytes.length - offset);
    // Reinterpret signed Int8Array values as raw bytes (0..255). Passing
    // negative numbers directly to String.fromCharCode creates non-Latin1
    // code units that browser btoa() rejects.
    const unsignedChunk = new Uint8Array(bytes.buffer, bytes.byteOffset + offset, length);
    binary += String.fromCharCode(...unsignedChunk);
  }
  return btoa(binary);
}

function sqliteSerializeValue(_key: string, value: unknown): unknown {
  if (value instanceof Int8Array || value instanceof Uint8Array) {
    return { [SQLITE_INT8_BLOB_TAG]: bytesToBase64(value) };
  }
  return value;
}

function sqliteSerializeRecord(record: GenerationKnowledgeRecord): string {
  const copy = { ...(record as Record<string, unknown>) };
  delete copy.generationId;
  return JSON.stringify(copy, sqliteSerializeValue);
}

function sqliteTransaction<T>(db: SqliteDatabase, work: () => T): T {
  db.exec('BEGIN IMMEDIATE');
  try {
    const result = work();
    db.exec('COMMIT');
    return result;
  } catch (error) {
    try {
      db.exec('ROLLBACK');
    } catch (rollbackError) {
      throw new AggregateError(
        [error, rollbackError],
        'SQLite transaction failed and rollback also failed.',
      );
    }
    throw error;
  }
}

export const SQLITE_BULK_LOAD_THRESHOLD = 10_000;

/**
 * Shared high-speed bulk-load PRAGMA wrapper for both opfs-sahpool and :memory:.
 * Temporarily switches journal_mode/synchronous OFF and allocates a 128 MiB cache
 * during bulk inserts, then always restores locking_mode/synchronous/journal_mode
 * back to WAL + NORMAL inside finally.
 */
export async function withHighSpeedBulkPragmas<T>(
  db: SqliteDatabase,
  work: () => T | Promise<T>,
): Promise<T> {
  db.exec([
    'PRAGMA journal_mode=OFF;',
    'PRAGMA synchronous=OFF;',
    'PRAGMA cache_size=-131072;',
    'PRAGMA temp_store=MEMORY;',
    'PRAGMA locking_mode=EXCLUSIVE;',
  ].join('\n'));
  try {
    return await work();
  } finally {
    try {
      db.exec([
        'PRAGMA locking_mode=NORMAL;',
        'PRAGMA synchronous=NORMAL;',
        'PRAGMA journal_mode=WAL;',
      ].join('\n'));
    } catch {
      // Keep original work error if DB closed.
    }
  }
}

function sqliteDropSecondaryIndexes(db: SqliteDatabase) {
  db.exec(
    SQLITE_SECONDARY_INDEX_NAMES
      .map((name) => `DROP INDEX IF EXISTS ${name};`)
      .join('\n')
  );
}

function sqliteCreateSecondaryIndexes(db: SqliteDatabase) {
  db.exec(SQLITE_SECONDARY_INDEXES_SQL);
}

export function sqliteGetMetadataValue(db: SqliteDatabase, key: string): unknown {
  const statement = db.prepare('SELECT value FROM metadata WHERE key = ?');
  try {
    statement.bind([key]);
    if (!statement.step()) return undefined;
    const row = statement.get({});
    const raw = row?.value;
    if (typeof raw !== 'string') return raw ?? undefined;
    try {
      return JSON.parse(raw) as unknown;
    } catch {
      return raw;
    }
  } finally {
    statement.finalize();
  }
}

export function sqliteGetPretrainedEmbeddingMetadata(db: SqliteDatabase): PretrainedEmbeddingMetadata | null {
  const stored = sqliteGetMetadataValue(db, 'pretrained-embedding-v1');
  if (stored && typeof stored === 'object' && !Array.isArray(stored) && 'value' in stored) {
    return (stored as { value?: unknown }).value as PretrainedEmbeddingMetadata | null;
  }
  return stored as PretrainedEmbeddingMetadata | null;
}

export function sqliteSetMetadataValue(db: SqliteDatabase, key: string, value: unknown) {
  const statement = db.prepare(
    'INSERT OR REPLACE INTO metadata(key, value, updatedAt) VALUES (?, ?, ?)'
  );
  try {
    statement.bind([key, JSON.stringify(value ?? null), new Date().toISOString()]);
    statement.step();
  } finally {
    statement.reset();
    statement.finalize();
  }
}

export function sqliteDeleteMetadataValue(db: SqliteDatabase, key: string) {
  const statement = db.prepare('DELETE FROM metadata WHERE key = ?');
  try {
    statement.bind([key]);
    statement.step();
  } finally {
    statement.reset();
    statement.finalize();
  }
}

function sqliteGetActivePointer(db: SqliteDatabase): SqliteActivePointer | null {
  const value = sqliteGetMetadataValue(db, GENERATION_ACTIVE_POINTER_KEY);
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const candidate = value as Record<string, unknown>;
  if (typeof candidate.generationId !== 'string' || !candidate.generationId) return null;
  return {
    generationId: candidate.generationId,
    revision: Number.isInteger(candidate.revision) ? candidate.revision as number : 0,
    ...(typeof candidate.updatedAt === 'string' ? { updatedAt: candidate.updatedAt } : {}),
  };
}

function sqlitePutActivePointer(db: SqliteDatabase, pointer: SqliteActivePointer) {
  sqliteSetMetadataValue(db, GENERATION_ACTIVE_POINTER_KEY, {
    generationId: pointer.generationId,
    revision: pointer.revision,
    updatedAt: pointer.updatedAt || new Date().toISOString(),
  });
}

function sqliteManifestFromRow(row: Record<string, unknown>): GenerationManifest {
  let sourceCounts: Record<string, number> = {};
  if (typeof row.sourceCounts === 'string') {
    try {
      const parsed = JSON.parse(row.sourceCounts) as unknown;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        sourceCounts = parsed as Record<string, number>;
      }
    } catch {
      sourceCounts = {};
    }
  }
  const manifest: GenerationManifest = {
    generationId: String(row.generationId),
    parentGenerationId: row.parentGenerationId != null ? String(row.parentGenerationId) : null,
    state: row.state as GenerationManifestState,
    sourceCounts,
    liveMutated: Number(row.liveMutated) === 1,
  };
  if (row.reason != null) manifest.reason = String(row.reason);
  if (row.schemaVersion != null) manifest.schemaVersion = Number(row.schemaVersion);
  if (row.createdAt != null) manifest.createdAt = String(row.createdAt);
  if (row.updatedAt != null) manifest.updatedAt = String(row.updatedAt);
  if (row.activatedAt != null) manifest.activatedAt = String(row.activatedAt);
  if (row.retainedAt != null) manifest.retainedAt = String(row.retainedAt);
  if (row.recordCount != null) manifest.recordCount = Number(row.recordCount);
  if (row.versionCount != null) manifest.versionCount = Number(row.versionCount);
  if (row.reviewCount != null) manifest.reviewCount = Number(row.reviewCount);
  manifest.checksum = row.checksum != null ? String(row.checksum) : null;
  if (row.validatedAt != null) manifest.validatedAt = String(row.validatedAt);
  return manifest;
}

function sqliteManifestToValues(manifest: GenerationManifest): SqliteBindable[] {
  return [
    manifest.generationId,
    manifest.parentGenerationId ?? null,
    manifest.state,
    manifest.reason ?? null,
    manifest.schemaVersion ?? null,
    manifest.createdAt ?? null,
    manifest.updatedAt ?? null,
    manifest.activatedAt ?? null,
    manifest.retainedAt ?? null,
    manifest.recordCount ?? null,
    manifest.versionCount ?? null,
    manifest.reviewCount ?? null,
    JSON.stringify(manifest.sourceCounts || {}),
    manifest.checksum ?? null,
    manifest.validatedAt ?? null,
    manifest.liveMutated ? 1 : 0,
  ];
}

function sqlitePutManifest(db: SqliteDatabase, manifest: GenerationManifest) {
  const statement = db.prepare(`INSERT OR REPLACE INTO knowledge_generations(
    generationId, parentGenerationId, state, reason, schemaVersion, createdAt, updatedAt,
    activatedAt, retainedAt, recordCount, versionCount, reviewCount, sourceCounts,
    checksum, validatedAt, liveMutated
  ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`);
  try {
    statement.bind(sqliteManifestToValues(manifest));
    statement.step();
  } finally {
    statement.reset();
    statement.finalize();
  }
}

function sqliteGetManifest(db: SqliteDatabase, generationId: string): GenerationManifest | null {
  const statement = db.prepare('SELECT * FROM knowledge_generations WHERE generationId = ?');
  try {
    statement.bind([generationId]);
    if (!statement.step()) return null;
    const row = statement.get({});
    return row ? sqliteManifestFromRow(row) : null;
  } finally {
    statement.finalize();
  }
}

function sqliteCountWhere(db: SqliteDatabase, table: string, generationId: string): number {
  const statement = db.prepare(`SELECT COUNT(*) AS total FROM ${table} WHERE generationId = ?`);
  try {
    statement.bind([generationId]);
    if (!statement.step()) return 0;
    return Number(statement.get({})?.total ?? 0);
  } finally {
    statement.finalize();
  }
}

/**
 * [SQLITE] Mirrors guardGenerationWritable for the SQLite primary path.
 * Runs synchronously inside BEGIN IMMEDIATE so barrier/pointer checks and the
 * liveMutated flag update share one transaction. The IDB variant remains the
 * fallback guard for storage transactions.
 */
function guardGenerationWritableSqlite(
  db: SqliteDatabase,
  {
    generationId,
    allowActiveWrites = false,
    expectedPointerRevision = null,
  }: {
    generationId: string;
    allowActiveWrites?: boolean;
    expectedPointerRevision?: number | null;
  },
) {
  const manifest = sqliteGetManifest(db, generationId);
  if (!manifest) {
    if (allowActiveWrites) {
      throw new Error(`Generation "${generationId}" manifest is missing.`);
    }
    return;
  }
  if (manifest.state === 'building') return;
  if (!allowActiveWrites || manifest.state !== 'active') {
    throw new Error(`Generation "${generationId}" is immutable in state "${manifest.state}".`);
  }
  const barrier = sqliteGetMetadataValue(db, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  if (isWriteBarrierActive(barrier)) {
    throw new Error('Knowledge writes are paused for a generation migration.');
  }
  const pointer = sqliteGetActivePointer(db);
  if (!pointer || pointer.generationId !== generationId) {
    const error = new Error(
      `Active generation pointer changed away from "${generationId}".`
    ) as Error & { code?: string };
    error.code = 'GENERATION_CHANGED';
    throw error;
  }
  if (expectedPointerRevision != null && pointer.revision !== expectedPointerRevision) {
    const error = new Error(
      `Active generation pointer revision changed (expected ${expectedPointerRevision}, got ${pointer.revision}).`
    ) as Error & { code?: string };
    error.code = 'GENERATION_CHANGED';
    throw error;
  }
  if (!manifest.liveMutated) {
    sqlitePutManifest(db, {
      ...manifest,
      liveMutated: true,
      updatedAt: new Date().toISOString(),
    });
  }
}

export function sqliteEnsureActiveGeneration(db: SqliteDatabase): SqliteActivePointer {
  const existing = sqliteGetActivePointer(db);
  if (existing?.generationId) return existing;
  const now = new Date().toISOString();
  sqliteTransaction(db, () => {
    sqlitePutManifest(db, {
      generationId: SQLITE_INITIAL_GENERATION_ID,
      parentGenerationId: null,
      state: 'active',
      reason: 'initial-generation',
      schemaVersion: SQLITE_SCHEMA_VERSION,
      createdAt: now,
      updatedAt: now,
      activatedAt: now,
      recordCount: 0,
      versionCount: 0,
      reviewCount: 0,
      sourceCounts: Object.fromEntries(KNOWLEDGE_SOURCES.map((source) => [source, 0])),
      checksum: null,
      validatedAt: now,
      liveMutated: false,
    });
    sqlitePutActivePointer(db, {
      generationId: SQLITE_INITIAL_GENERATION_ID,
      revision: 1,
      updatedAt: now,
    });
    sqliteSetMetadataValue(db, GENERATION_CUTOVER_KEY, {
      mode: 'generation',
      activeGenerationId: SQLITE_INITIAL_GENERATION_ID,
      reason: 'generation-only',
      updatedAt: now,
    });
  });
  return { generationId: SQLITE_INITIAL_GENERATION_ID, revision: 1, updatedAt: now };
}

function sqliteTableExists(db: SqliteDatabase, tableName: string): boolean {
  const statement = db.prepare(
    "SELECT 1 AS found FROM sqlite_master WHERE type IN ('table','view') AND name = ? LIMIT 1"
  );
  try {
    statement.bind([tableName]);
    return statement.step();
  } finally {
    statement.finalize();
  }
}

/**
 * [SQLITE] Bulk writer for the SQLite primary path. Normalizes per batch
 * (never materializes the whole input array) and writes canonical records +
 * derived postings inside BEGIN IMMEDIATE transactions guarded by
 * guardGenerationWritableSqlite.
 */
export async function putKnowledgeRecordsSqlite(
  db: SqliteDatabase,
  records: unknown[],
  {
    source = 'pack',
    batchSize = 250,
    conflictPolicy = 'replace',
    respectVerified = true,
    onProgress,
    prenormalized = false,
    expectedPointerRevision = null,
  }: SqlitePutRecordsOptions = {},
): Promise<SqlitePutRecordsResult> {
  if (!Array.isArray(records)) {
    throw new TypeError('records must be an array.');
  }
  validateSqlitePutRecordsOptions(batchSize, conflictPolicy, onProgress);

  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  const pinnedRevision = expectedPointerRevision ?? pointer.revision;
  const useBulkOptimizations = records.length >= SQLITE_BULK_LOAD_THRESHOLD;

  const runIngest = async (): Promise<SqlitePutRecordsResult> => {
    const generationInitiallyEmpty = sqliteCountWhere(db, 'knowledge_records', generationId) === 0;
    const deferSecondaryIndexes = useBulkOptimizations;
    if (deferSecondaryIndexes) {
      sqliteDropSecondaryIndexes(db);
    }

    let insertRecord: SqliteStatement | null = null;
    let recordExists: SqliteStatement | null = null;
    const lookupStatements = new Map<string, {
      remove: SqliteStatement | null;
      insert: SqliteStatement;
    }>();
    let ftsDelete: SqliteStatement | null = null;
    let ftsInsert: SqliteStatement | null = null;

    const seen = new Set<string>();
    let written = 0;
    let skipped = 0;
    let batches = 0;

    try {
      insertRecord = db.prepare(
        'INSERT OR REPLACE INTO knowledge_records(generationId, source, id, record, normalized_question, pretrained_embedding) VALUES (?, ?, ?, ?, ?, ?)'
      );
      const activeInsertRecord = insertRecord;
      recordExists = generationInitiallyEmpty
        ? null
        : db.prepare(
          'SELECT 1 AS found FROM knowledge_records WHERE generationId = ? AND source = ? AND id = ? LIMIT 1'
        );
      for (const [storeName, tableName] of Object.entries(SQLITE_LOOKUP_TABLES)) {
        const remove = generationInitiallyEmpty
          ? null
          : db.prepare(`DELETE FROM ${tableName} WHERE generationId = ? AND source = ? AND recordId = ?`);
        let insert: SqliteStatement;
        try {
          insert = db.prepare(`INSERT OR REPLACE INTO ${tableName}(generationId, value, source, recordId) VALUES (?, ?, ?, ?)`);
        } catch (error) {
          remove?.finalize();
          throw error;
        }
        lookupStatements.set(storeName, { remove, insert });
      }
      // [SQLITE] FTS5 postings mirror each canonical record for BM25 search.
      const ftsAvailable = sqliteTableExists(db, 'knowledge_fts');
      ftsDelete = ftsAvailable && !generationInitiallyEmpty
        ? db.prepare('DELETE FROM knowledge_fts WHERE generation_id = ? AND source = ? AND record_id = ?')
        : null;
      ftsInsert = ftsAvailable
        ? db.prepare('INSERT INTO knowledge_fts(generation_id, source, record_id, question, answer, keywords) VALUES (?, ?, ?, ?, ?, ?)')
        : null;

      for (let offset = 0; offset < records.length; offset += batchSize) {
        const chunk = records.slice(offset, offset + batchSize) as KnowledgeRecordInput[];
        const prepared: GenerationKnowledgeRecord[] = [];
        for (const record of chunk) {
          if (!record || typeof record !== 'object' || Array.isArray(record)) {
            throw new TypeError('Every generation record must be an object.');
          }
          const recordSource = requireNonEmptyString(record.source || source || 'pack', 'record.source');
          const normalized = prenormalized
            ? (record.generationId === generationId && record.source === recordSource
              ? record
              : { ...record, generationId, source: recordSource }) as GenerationKnowledgeRecord
            : { ...normalizeGenerationRecord(record, recordSource, record.id), generationId };
          const identity = JSON.stringify([recordSource, normalized.id]);
          if (seen.has(identity)) {
            throw new Error(`Duplicate record identity in generation batch: ${recordSource}/${normalized.id}.`);
          }
          seen.add(identity);
          prepared.push(normalized);
        }

        if (!prepared.length) continue;

        const pretrainedMetadata = sqliteGetPretrainedEmbeddingMetadata(db);
        if (pretrainedMetadata?.ready) {
          const needsEmbedding = prepared.filter((record) => !record.pretrainedEmbedding);
          if (needsEmbedding.length) {
            await attachCachedPretrainedEmbeddingsInBatches(
              needsEmbedding,
              () => Promise.resolve(pretrainedMetadata),
              getRecordEmbeddingInput,
              16,
            );
          }
        }

        sqliteTransaction(db, () => {
          guardGenerationWritableSqlite(db, {
            generationId,
            allowActiveWrites: true,
            expectedPointerRevision: pinnedRevision,
          });
          for (const canonical of prepared) {
            const effectivePolicy = respectVerified
              ? resolveRecordConflictPolicy(canonical, conflictPolicy)
              : conflictPolicy;
            if (effectivePolicy === 'skip' && recordExists) {
              recordExists.bind([generationId, canonical.source, canonical.id]);
              const exists = recordExists.step();
              recordExists.reset();
              if (exists) {
                skipped += 1;
                continue;
              }
            }
            const embedding = canonical.pretrainedEmbedding;
            activeInsertRecord.bind([
              generationId,
              canonical.source,
              canonical.id,
              sqliteSerializeRecord(canonical),
              typeof canonical.normalizedQuestion === 'string' ? canonical.normalizedQuestion : null,
              embedding ?? null,
            ]);
            activeInsertRecord.step();
            activeInsertRecord.reset();
            written += 1;

            if (ftsInsert) {
              if (ftsDelete) {
                ftsDelete.bind([generationId, canonical.source, canonical.id]);
                ftsDelete.step();
                ftsDelete.reset();
              }
              ftsInsert.bind([
                generationId,
                canonical.source,
                canonical.id,
                canonical.normalizedQuestion || canonical.question || '',
                canonical.answer || '',
                (canonical.keywords || []).join(' '),
              ]);
              ftsInsert.step();
              ftsInsert.reset();
            }

            const postings = buildGenerationIndexRows(canonical, { generationId });
            for (const storeName of Object.keys(SQLITE_LOOKUP_TABLES)) {
              const statements = lookupStatements.get(storeName);
              if (!statements) continue;
              if (statements.remove) {
                statements.remove.bind([generationId, canonical.source, canonical.id]);
                statements.remove.step();
                statements.remove.reset();
              }
              for (const row of postings[storeName] || []) {
                statements.insert.bind([generationId, row.value, row.source, row.recordId]);
                statements.insert.step();
                statements.insert.reset();
              }
            }
          }
        });

        batches += 1;
        if (typeof onProgress === 'function') {
          await onProgress({
            written,
            skipped,
            total: records.length,
            batchesCompleted: batches,
            nextOffset: offset + chunk.length,
          });
        }
      }
    } finally {
      insertRecord?.finalize();
      recordExists?.finalize();
      ftsDelete?.finalize();
      ftsInsert?.finalize();
      for (const statements of lookupStatements.values()) {
        statements.remove?.finalize();
        statements.insert.finalize();
      }
      if (deferSecondaryIndexes) {
        sqliteCreateSecondaryIndexes(db);
      }
    }

    return { written, skipped, batches };
  };

  return useBulkOptimizations ? withHighSpeedBulkPragmas(db, runIngest) : runIngest();
}

function sqliteGenerationCounts(db: SqliteDatabase, generationId: string) {
  const sourceCounts: Record<string, number> = {};
  for (const source of KNOWLEDGE_SOURCES) {
    const statement = db.prepare(
      'SELECT COUNT(*) AS total FROM knowledge_records WHERE generationId = ? AND source = ?'
    );
    try {
      statement.bind([generationId, source]);
      statement.step();
      sourceCounts[source] = Number(statement.get({})?.total ?? 0);
    } finally {
      statement.finalize();
    }
  }
  return {
    recordCount: Object.values(sourceCounts).reduce((sum, value) => sum + value, 0),
    versionCount: sqliteCountWhere(db, 'knowledge_versions', generationId),
    reviewCount: sqliteCountWhere(db, 'knowledge_reviews', generationId),
    sourceCounts,
  };
}

function sqliteVerifyGenerationIntegrity(
  db: SqliteDatabase,
  generationId: string,
  { verifyChecksum = true }: { verifyChecksum?: boolean } = {},
): SqliteGenerationHealth {
  const manifest = sqliteGetManifest(db, generationId);
  if (!manifest) {
    return { ok: false, generationId, reason: 'missing_manifest' };
  }
  if (!['ready', 'active', 'retained', 'building', 'validating'].includes(manifest.state)) {
    return { ok: false, generationId, state: manifest.state, reason: 'invalid_state' };
  }
  if (manifest.state === 'active') {
    const pointer = sqliteGetActivePointer(db);
    if (!pointer || pointer.generationId !== generationId) {
      return { ok: false, generationId, state: manifest.state, reason: 'pointer_mismatch' };
    }
  }
  const counts = sqliteGenerationCounts(db, generationId);
  const enforceCounts = ['ready', 'active', 'retained'].includes(manifest.state) && !manifest.liveMutated;
  if (enforceCounts && (
    counts.recordCount !== manifest.recordCount ||
    counts.versionCount !== manifest.versionCount ||
    counts.reviewCount !== manifest.reviewCount
  )) {
    return {
      ok: false,
      generationId,
      state: manifest.state,
      reason: 'count_mismatch',
      expected: {
        recordCount: manifest.recordCount,
        versionCount: manifest.versionCount,
        reviewCount: manifest.reviewCount,
      },
      actual: { ...counts },
    };
  }
  void verifyChecksum;
  return {
    ok: true,
    generationId,
    state: manifest.state,
    liveMutated: manifest.liveMutated,
    ...counts,
  };
}

async function sqliteCloneGenerationSnapshot(
  db: SqliteDatabase,
  sourceGenerationId: string,
  targetGenerationId: string,
  { onProgress }: { onProgress?: SqliteCutoverOptions['onProgress'] } = {},
) {
  const now = new Date().toISOString();
  sqlitePutManifest(db, {
    generationId: targetGenerationId,
    parentGenerationId: sourceGenerationId,
    state: 'building',
    reason: 'generation-snapshot',
    schemaVersion: SQLITE_SCHEMA_VERSION,
    createdAt: now,
    updatedAt: now,
    recordCount: 0,
    versionCount: 0,
    reviewCount: 0,
    sourceCounts: {},
    checksum: null,
    liveMutated: false,
  });

  try {
    let copiedRecords = 0;
    for (const source of KNOWLEDGE_SOURCES) {
      let afterId = '';
      while (true) {
        const statement = db.prepare(
          `SELECT id, record, normalized_question, pretrained_embedding FROM knowledge_records
           WHERE generationId = ? AND source = ? AND id > ?
           ORDER BY id LIMIT 200`
        );
        const rows: Array<{ id: string; record: string; normalized_question: SqliteBindable; pretrained_embedding: SqliteBindable }> = [];
        try {
          statement.bind([sourceGenerationId, source, afterId]);
          while (statement.step()) {
            const row = statement.get({});
            if (row) {
              rows.push({
                id: String(row.id),
                record: String(row.record),
                normalized_question: (row.normalized_question ?? null) as SqliteBindable,
                pretrained_embedding: (row.pretrained_embedding ?? null) as SqliteBindable,
              });
            }
          }
        } finally {
          statement.finalize();
        }
        if (!rows.length) break;
        afterId = rows[rows.length - 1].id;

        sqliteTransaction(db, () => {
          const insert = db.prepare(
            'INSERT OR IGNORE INTO knowledge_records(generationId, source, id, record, normalized_question, pretrained_embedding) VALUES (?, ?, ?, ?, ?, ?)'
          );
          try {
            for (const row of rows) {
              insert.bind([targetGenerationId, source, row.id, row.record, row.normalized_question, row.pretrained_embedding]);
              insert.step();
              insert.reset();
            }
          } finally {
            insert.finalize();
          }
        });
        copiedRecords += rows.length;
        await onProgress?.({ generationId: targetGenerationId, phase: 'records', copied: copiedRecords });
        if (rows.length < 200) break;
      }
    }

    // Derived postings are cloned set-based per lookup table.
    sqliteTransaction(db, () => {
      for (const tableName of Object.values(SQLITE_LOOKUP_TABLES)) {
        db.exec(
          `INSERT OR IGNORE INTO ${tableName}(generationId, value, source, recordId)
           SELECT '${targetGenerationId.replace(/'/g, "''")}', value, source, recordId
           FROM ${tableName} WHERE generationId = '${sourceGenerationId.replace(/'/g, "''")}'`
        );
      }
    });

    let copiedVersions = 0;
    let afterVersionRowid = 0;
    while (true) {
      const statement = db.prepare(
        `SELECT rowid, source, recordId, versionId, version FROM knowledge_versions
         WHERE generationId = ? AND rowid > ? ORDER BY rowid LIMIT ${SQLITE_HISTORY_PAGE_SIZE}`
      );
      const rows: Array<{ rowid: number; source: string; recordId: string; versionId: string; version: string }> = [];
      try {
        statement.bind([sourceGenerationId, afterVersionRowid]);
        while (statement.step()) {
          const row = statement.get({});
          if (row) {
            rows.push({
              rowid: Number(row.rowid),
              source: String(row.source),
              recordId: String(row.recordId),
              versionId: String(row.versionId),
              version: String(row.version),
            });
          }
        }
      } finally {
        statement.finalize();
      }
      if (!rows.length) break;
      afterVersionRowid = rows[rows.length - 1].rowid;
      sqliteTransaction(db, () => {
        const insert = db.prepare(
          'INSERT OR IGNORE INTO knowledge_versions(generationId, source, recordId, versionId, version) VALUES (?, ?, ?, ?, ?)'
        );
        try {
          for (const row of rows) {
            insert.bind([targetGenerationId, row.source, row.recordId, row.versionId, row.version]);
            insert.step();
            insert.reset();
          }
        } finally {
          insert.finalize();
        }
      });
      copiedVersions += rows.length;
      await onProgress?.({ generationId: targetGenerationId, phase: 'versions', copied: copiedVersions });
      if (rows.length < SQLITE_HISTORY_PAGE_SIZE) break;
    }

    let copiedReviews = 0;
    let afterProposalId = '';
    while (true) {
      const statement = db.prepare(
        `SELECT proposalId, status, proposal FROM knowledge_reviews
         WHERE generationId = ? AND proposalId > ?
         ORDER BY proposalId LIMIT ${SQLITE_HISTORY_PAGE_SIZE}`
      );
      const rows: Array<{ proposalId: string; status: string; proposal: string }> = [];
      try {
        statement.bind([sourceGenerationId, afterProposalId]);
        while (statement.step()) {
          const row = statement.get({});
          if (row) {
            rows.push({
              proposalId: String(row.proposalId),
              status: String(row.status),
              proposal: String(row.proposal),
            });
          }
        }
      } finally {
        statement.finalize();
      }
      if (!rows.length) break;
      afterProposalId = rows[rows.length - 1].proposalId;
      sqliteTransaction(db, () => {
        const insert = db.prepare(
          'INSERT OR IGNORE INTO knowledge_reviews(generationId, proposalId, status, proposal) VALUES (?, ?, ?, ?)'
        );
        try {
          for (const row of rows) {
            insert.bind([targetGenerationId, row.proposalId, row.status, row.proposal]);
            insert.step();
            insert.reset();
          }
        } finally {
          insert.finalize();
        }
      });
      copiedReviews += rows.length;
      await onProgress?.({ generationId: targetGenerationId, phase: 'reviews', copied: copiedReviews });
      if (rows.length < SQLITE_HISTORY_PAGE_SIZE) break;
    }

    const counts = sqliteGenerationCounts(db, targetGenerationId);
    const readyAt = new Date().toISOString();
    sqlitePutManifest(db, {
      generationId: targetGenerationId,
      parentGenerationId: sourceGenerationId,
      state: 'ready',
      reason: 'generation-snapshot',
      schemaVersion: SQLITE_SCHEMA_VERSION,
      createdAt: now,
      updatedAt: readyAt,
      recordCount: counts.recordCount,
      versionCount: counts.versionCount,
      reviewCount: counts.reviewCount,
      sourceCounts: counts.sourceCounts,
      checksum: null,
      validatedAt: readyAt,
      liveMutated: false,
    });
  } catch (error) {
    sqliteDeleteGeneration(db, targetGenerationId);
    throw error;
  }
}

function sqliteEscapeSqlLiteral(value: string): string {
  return value.replace(/'/g, "''");
}

function sqliteDeleteGeneration(db: SqliteDatabase, generationId: string): boolean {
  const pointer = sqliteGetActivePointer(db);
  if (pointer?.generationId === generationId) {
    throw new Error('Cannot delete the active generation.');
  }
  if (!sqliteGetManifest(db, generationId)) {
    return false;
  }
  disposePretrainedHnswIndexCache(generationId);
  const literal = sqliteEscapeSqlLiteral(generationId);
  sqliteTransaction(db, () => {
    db.exec(`DELETE FROM knowledge_records WHERE generationId = '${literal}'`);
    for (const tableName of Object.values(SQLITE_LOOKUP_TABLES)) {
      db.exec(`DELETE FROM ${tableName} WHERE generationId = '${literal}'`);
    }
    db.exec(`DELETE FROM knowledge_versions WHERE generationId = '${literal}'`);
    db.exec(`DELETE FROM knowledge_reviews WHERE generationId = '${literal}'`);
    db.exec(`DELETE FROM knowledge_generations WHERE generationId = '${literal}'`);
    sqliteDeleteMetadataValue(db, `${GENERATION_CLEANUP_PREFIX}${generationId}`);
  });
  return true;
}

/**
 * [SQLITE] SQLite-primary equivalent of
 * GenerationLifecycleManager._switchActiveGeneration. Barrier check, manifest
 * validation, previous-generation retention, pointer flip, cutover config and
 * extra metadata writes all run inside one BEGIN IMMEDIATE transaction.
 * BroadcastChannel emission stays with the caller via sqliteEmitGenerationMessages.
 */
export function switchActiveGenerationSqlite(
  db: SqliteDatabase,
  generationId: string,
  {
    timestamp,
    requiredState,
    disallowCurrentTarget = false,
    cutover = null,
    extraMetadataPuts = [],
    deleteMetadataKeys = [],
    rollback = false,
    checkWriteBarrier = false,
    abortMessage,
  }: {
    timestamp: string;
    requiredState: GenerationManifestState;
    disallowCurrentTarget?: boolean;
    cutover?: { reason?: string } | null;
    extraMetadataPuts?: MetadataPut[];
    deleteMetadataKeys?: string[];
    rollback?: boolean;
    checkWriteBarrier?: boolean;
    abortMessage?: string;
  },
): { pointer: ActiveGenerationPointer; cutover: Record<string, unknown> | null } {
  return sqliteTransaction(db, () => {
    if (checkWriteBarrier) {
      const barrier = sqliteGetMetadataValue(db, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
      if (isWriteBarrierActive(barrier)) {
        throw new Error('Knowledge writes are paused for a generation migration.');
      }
    }
    const current = sqliteGetActivePointer(db);
    const target = sqliteGetManifest(db, generationId);
    if (!target || target.state !== requiredState ||
      (disallowCurrentTarget && current?.generationId === generationId)) {
      throw new Error(abortMessage ||
        (rollback ? 'Generation rollback was aborted.' : 'Generation activation was aborted.'));
    }
    const wasmStorageOps = getWasmStorageOpsEngine();
    if (wasmStorageOps?.validateGenerationTransition) {
      wasmStorageOps.validateGenerationTransition(
        target.state,
        'active',
        typeof target.checksum === 'string' ? target.checksum : null,
      );
    }
    const revision = (current?.revision || 0) + 1;
    if (current?.generationId && current.generationId !== generationId) {
      const previous = sqliteGetManifest(db, current.generationId);
      if (previous) {
        sqlitePutManifest(db, {
          ...previous,
          state: 'retained',
          retainedAt: timestamp,
          updatedAt: timestamp,
        });
      }
    }
    sqlitePutManifest(db, {
      ...target,
      state: 'active',
      activatedAt: timestamp,
      updatedAt: timestamp,
    });
    const pointer: ActiveGenerationPointer = {
      key: GENERATION_ACTIVE_POINTER_KEY,
      generationId,
      revision,
      updatedAt: timestamp,
    };
    sqlitePutActivePointer(db, pointer);
    let nextCutover: Record<string, unknown> | null = null;
    if (cutover && typeof cutover === 'object') {
      nextCutover = {
        mode: 'generation',
        activeGenerationId: generationId,
        ...(cutover.reason ? { reason: cutover.reason } : {}),
        updatedAt: timestamp,
      };
      sqliteSetMetadataValue(db, GENERATION_CUTOVER_KEY, nextCutover);
    }
    for (const item of extraMetadataPuts) {
      if (item && typeof item.key === 'string' && item.key) {
        sqliteSetMetadataValue(db, item.key, item.value);
      }
    }
    for (const key of deleteMetadataKeys) {
      if (typeof key === 'string' && key) {
        sqliteDeleteMetadataValue(db, key);
      }
    }
    return { pointer, cutover: nextCutover };
  });
}

// [SQLITE] Reuse one BroadcastChannel per realm: closing a channel immediately
// after postMessage can drop undelivered messages on some runtimes (Node
// worker_threads), which would break cross-tab generation sync.
let sqliteGenerationChannel: BroadcastChannel | null = null;

// [SQLITE] Same-tab listeners registered by knowledgeDatabase.onGenerationChange.
// BroadcastChannel only reaches *other* channel objects, so local subscribers
// must be dispatched directly (mirrors emitGenerationBroadcast semantics).
type SqliteGenerationEventListener = (message: Record<string, unknown>) => void;
const sqliteGenerationEventListeners = new Set<SqliteGenerationEventListener>();

export function onSqliteGenerationEvent(listener: SqliteGenerationEventListener): () => void {
  if (typeof listener !== 'function') throw new TypeError('listener must be a function.');
  sqliteGenerationEventListeners.add(listener);
  return () => sqliteGenerationEventListeners.delete(listener);
}

function sqliteEmitGenerationMessages(
  pointer: ActiveGenerationPointer,
  cutover: Record<string, unknown> | null,
  rollback: boolean,
) {
  const messages: Array<Record<string, unknown>> = [{
    type: 'active-generation-changed',
    ...pointer,
    ...(rollback ? { rollback: true } : {}),
  }];
  if (cutover) {
    messages.push({ type: 'generation-cutover-changed', ...cutover });
  }
  for (const listener of sqliteGenerationEventListeners) {
    for (const message of messages) {
      try { listener(message); } catch { /* listener failure must not break sync */ }
    }
  }
  if (typeof BroadcastChannel === 'undefined') return;
  try {
    if (!sqliteGenerationChannel) {
      sqliteGenerationChannel = new BroadcastChannel('demi-generation');
      (sqliteGenerationChannel as BroadcastChannel & { unref?: () => void }).unref?.();
    }
    for (const message of messages) {
      sqliteGenerationChannel.postMessage(message);
    }
  } catch {
    // BroadcastChannel unavailable
  }
}

export interface SqliteCutoverConfig {
  mode: string;
  activeGenerationId: string | null;
  [key: string]: unknown;
}

function sqliteGetCutoverConfig(db: SqliteDatabase): SqliteCutoverConfig {
  const entry = sqliteGetMetadataValue(db, GENERATION_CUTOVER_KEY);
  const pointer = sqliteGetActivePointer(db);
  const payload = entry && typeof entry === 'object' && !Array.isArray(entry)
    ? { ...(entry as Record<string, unknown>) }
    : {};
  delete payload.dualWriteLegacy;
  return {
    ...payload,
    mode: 'generation',
    activeGenerationId: pointer?.generationId || (payload.activeGenerationId as string | undefined) || null,
  };
}

/**
 * [SQLITE] SQLite-primary equivalent of enableGenerationCutover. Clones the
 * active snapshot with keyset pagination (200 records/source, 500
 * versions/reviews), marks it ready with real counts, verifies integrity,
 * then switches the active pointer inside one IMMEDIATE transaction.
 */
export async function enableGenerationCutoverSqlite(
  db: SqliteDatabase,
  {
    generationId = null,
    verifyChecksum = true,
    onProgress,
  }: SqliteCutoverOptions = {},
): Promise<SqliteCutoverResult> {
  const pointer = sqliteGetActivePointer(db);
  if (!pointer?.generationId) {
    throw new Error('Không tìm thấy generation đang hoạt động trong kho dữ liệu.');
  }
  let targetId = generationId;
  if (!targetId) {
    targetId = createUniqueId('gen-cutover');
    await sqliteCloneGenerationSnapshot(db, pointer.generationId, targetId, { onProgress });
  }
  const manifest = sqliteGetManifest(db, targetId);
  if (!manifest) {
    throw new Error(`Không tìm thấy generation "${targetId}" để kích hoạt.`);
  }
  const health = sqliteVerifyGenerationIntegrity(db, targetId, { verifyChecksum });
  if (!health.ok) {
    throw new Error(`Generation "${targetId}" không đạt kiểm tra toàn vẹn: ${health.reason}.`);
  }
  const timestamp = new Date().toISOString();
  let switched: { pointer: ActiveGenerationPointer; cutover: Record<string, unknown> | null };
  let rollback = false;
  if (manifest.state === 'ready') {
    switched = switchActiveGenerationSqlite(db, targetId, {
      timestamp,
      requiredState: 'ready',
      cutover: { reason: 'enable-cutover' },
    });
  } else if (manifest.state === 'retained') {
    rollback = true;
    switched = switchActiveGenerationSqlite(db, targetId, {
      timestamp,
      requiredState: 'retained',
      disallowCurrentTarget: true,
      cutover: { reason: 'enable-cutover' },
      rollback: true,
    });
  } else if (manifest.state === 'active' && pointer.generationId === targetId) {
    sqliteSetMetadataValue(db, GENERATION_CUTOVER_KEY, {
      mode: 'generation',
      activeGenerationId: targetId,
      reason: 'enable-cutover',
      updatedAt: timestamp,
    });
    switched = {
      pointer: {
        key: GENERATION_ACTIVE_POINTER_KEY,
        generationId: targetId,
        revision: pointer.revision,
        updatedAt: pointer.updatedAt || timestamp,
      },
      cutover: sqliteGetCutoverConfig(db),
    };
  } else {
    throw new Error(`Không thể kích hoạt generation ở trạng thái "${manifest.state}".`);
  }
  sqliteEmitGenerationMessages(switched.pointer, switched.cutover, rollback);
  return {
    cutover: sqliteGetCutoverConfig(db),
    pointer: switched.pointer,
    health,
  };
}

// ---------------------------------------------------------------------------
// [SQLITE] Read/query port: record hydration, cursor pages, versions, reviews
// and lexical/vector candidate search over the SQLite generation tables.
// These helpers mirror GenerationKnowledgeRepository semantics so callers can
// switch stores without changing observable behavior.
// ---------------------------------------------------------------------------

function base64ToBytes(base64: string): Uint8Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function sqliteDeserializeTaggedValue(_key: string, value: unknown): unknown {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const candidate = value as Record<string, unknown>;
    const tag = candidate[SQLITE_INT8_BLOB_TAG];
    if (typeof tag === 'string' && Object.keys(candidate).length === 1) {
      const bytes = base64ToBytes(tag);
      return new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    }
  }
  return value;
}

function sqliteDeserializeRecord(raw: unknown, generationId: string): GenerationKnowledgeRecord | null {
  if (typeof raw !== 'string') return null;
  try {
    const parsed = JSON.parse(raw, sqliteDeserializeTaggedValue) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
    return { ...parsed, generationId } as GenerationKnowledgeRecord;
  } catch {
    return null;
  }
}

function sqliteDeserializeJson(raw: unknown, generationId: string): Record<string, unknown> | null {
  if (typeof raw !== 'string') return null;
  try {
    const parsed = JSON.parse(raw, sqliteDeserializeTaggedValue) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
    return { ...(parsed as Record<string, unknown>), generationId };
  } catch {
    return null;
  }
}

function sqliteQueryRows(
  db: SqliteDatabase,
  sql: string,
  bindings: SqliteBindable[],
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

const SQLITE_SNAPSHOT_BATCH_SIZE = 250;
const SQLITE_SNAPSHOT_BATCH_YIELD_INTERVAL = 16;

function finishSqliteSnapshot(
  requestId: string,
  synced: boolean,
): void {
  const transfer = sqliteSnapshotTransfers.get(requestId);
  if (!transfer) return;
  sqliteSnapshotTransfers.delete(requestId);
  clearTimeout(transfer.timeout);
  transfer.finish(synced);
}

async function sendActiveGenerationSnapshot(
  requestId: string,
  requesterId: string,
): Promise<void> {
  if (!sqliteKnowledgeUsesOpfs || requesterId === sqliteRealmId) return;
  const db = await sqliteKnowledgePromise;
  if (!db || !sqliteKnowledgeUsesOpfs || !sqliteSynchronizationChannel) return;
  const generationId = sqliteEnsureActiveGeneration(db).generationId;
  const total = sqliteCountRecords(db, generationId);
  sqliteSynchronizationChannel.postMessage({
    type: 'sqlite-snapshot-start',
    requestId,
    ownerId: sqliteRealmId,
    total,
  });
  for (let offset = 0; offset < total; offset += SQLITE_SNAPSHOT_BATCH_SIZE) {
    const rows = sqliteQueryRows(
      db,
      'SELECT record FROM knowledge_records WHERE generationId = ? ORDER BY source, id LIMIT ? OFFSET ?',
      [generationId, SQLITE_SNAPSHOT_BATCH_SIZE, offset],
    );
    const records = rows
      .map((row) => sqliteDeserializeRecord(row.record, generationId))
      .filter((record): record is GenerationKnowledgeRecord => record !== null);
    sqliteSynchronizationChannel.postMessage({
      type: 'sqlite-snapshot-batch',
      requestId,
      ownerId: sqliteRealmId,
      records,
    });
    if (
      (offset / SQLITE_SNAPSHOT_BATCH_SIZE + 1) % SQLITE_SNAPSHOT_BATCH_YIELD_INTERVAL === 0
    ) {
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
  }
  sqliteSynchronizationChannel.postMessage({
    type: 'sqlite-snapshot-end',
    requestId,
    ownerId: sqliteRealmId,
    total,
  });
}

function ensureSqliteSynchronizationChannel(): BroadcastChannel | null {
  if (typeof BroadcastChannel === 'undefined') return null;
  if (sqliteSynchronizationChannel) return sqliteSynchronizationChannel;
  try {
    const channel = new BroadcastChannel('demi-generation');
    channel.onmessage = (event: MessageEvent<unknown>) => {
      const message = event.data !== null && typeof event.data === 'object' && !Array.isArray(event.data)
        ? event.data as Record<string, unknown>
        : null;
      if (!message || typeof message.type !== 'string') return;

      if (message.type === 'sqlite-snapshot-request') {
        if (
          typeof message.requestId === 'string' &&
          typeof message.requesterId === 'string'
        ) {
          void sendActiveGenerationSnapshot(message.requestId, message.requesterId)
            .catch((error: unknown) => {
              console.info('Demi: không thể gửi bản sao kho SQLite qua BroadcastChannel.', error);
            });
        }
        return;
      }

      if (typeof message.requestId !== 'string') return;
      const transfer = sqliteSnapshotTransfers.get(message.requestId);
      if (!transfer) return;
      if (
        typeof message.ownerId !== 'string' ||
        (transfer.ownerId !== null && transfer.ownerId !== message.ownerId)
      ) {
        return;
      }

      if (message.type === 'sqlite-snapshot-start') {
        if (!Number.isSafeInteger(message.total) || (message.total as number) < 0) {
          finishSqliteSnapshot(message.requestId, false);
          return;
        }
        transfer.ownerId = message.ownerId;
        transfer.total = message.total as number;
        return;
      }
      if (transfer.ownerId === null || transfer.ownerId !== message.ownerId) return;

      if (message.type === 'sqlite-snapshot-batch') {
        if (!Array.isArray(message.records)) return;
        const records = message.records.filter(
          (record): record is GenerationKnowledgeRecord =>
            record !== null &&
            typeof record === 'object' &&
            !Array.isArray(record) &&
            typeof (record as Record<string, unknown>).id === 'string' &&
            typeof (record as Record<string, unknown>).source === 'string',
        );
        transfer.received += records.length;
        transfer.importTail = transfer.importTail.then(async () => {
          if (records.length) {
            await putKnowledgeRecordsSqlite(transfer.db, records, {
              batchSize: SQLITE_SNAPSHOT_BATCH_SIZE,
              conflictPolicy: 'replace',
              respectVerified: false,
              prenormalized: true,
            });
          }
        });
        void transfer.importTail.catch((error: unknown) => {
          console.info('Demi: không thể áp dụng bản sao kho SQLite trong :memory:.', error);
          finishSqliteSnapshot(message.requestId as string, false);
        });
        return;
      }

      if (message.type === 'sqlite-snapshot-end') {
        void transfer.importTail.then(() => {
          finishSqliteSnapshot(
            message.requestId as string,
            transfer.total === transfer.received &&
              message.total === transfer.received,
          );
        }).catch((error: unknown) => {
          console.info('Demi: đồng bộ bản sao kho SQLite thất bại.', error);
          finishSqliteSnapshot(message.requestId as string, false);
        });
      }
    };
    (channel as BroadcastChannel & { unref?: () => void }).unref?.();
    sqliteSynchronizationChannel = channel;
    return channel;
  } catch (error) {
    console.info('Demi: BroadcastChannel không khả dụng cho đồng bộ SQLite.', error);
    return null;
  }
}

async function synchronizeMemoryStoreFromPrimary(db: SqliteDatabase): Promise<void> {
  const channel = ensureSqliteSynchronizationChannel();
  if (!channel || typeof window === 'undefined' && !isDedicatedWorkerScope()) return;
  sqliteEnsureActiveGeneration(db);

  const requestId = `${sqliteRealmId}-${Date.now()}-${Math.random()}`;
  const synced = await new Promise<boolean>((resolve) => {
    const timeout = setTimeout(
      () => finishSqliteSnapshot(requestId, false),
      SQLITE_MEMORY_SYNC_TIMEOUT_MS,
    );
    sqliteSnapshotTransfers.set(requestId, {
      db,
      ownerId: null,
      received: 0,
      total: null,
      importTail: Promise.resolve(),
      timeout,
      finish: resolve,
    });
    try {
      channel.postMessage({
        type: 'sqlite-snapshot-request',
        requestId,
        requesterId: sqliteRealmId,
      });
    } catch (error) {
      console.info('Demi: không thể yêu cầu bản sao SQLite qua BroadcastChannel.', error);
      finishSqliteSnapshot(requestId, false);
    }
  });
  if (!synced) {
    console.info(
      'Demi: không nhận được bản sao SQLite từ tab đang giữ OPFS; :memory: sẽ dùng dữ liệu sẵn có trong phiên này.',
    );
  }
}

function closeSqliteSynchronizationChannel(): void {
  for (const requestId of sqliteSnapshotTransfers.keys()) {
    finishSqliteSnapshot(requestId, false);
  }
  try {
    sqliteSynchronizationChannel?.close();
  } finally {
    sqliteSynchronizationChannel = null;
  }
}

function sqliteQueryRow(
  db: SqliteDatabase,
  sql: string,
  bindings: SqliteBindable[],
): Record<string, unknown> | null {
  return sqliteQueryRows(db, sql, bindings)[0] ?? null;
}

/** Active generation id in the SQLite store (null when no pointer). */
export function sqliteActiveGenerationId(db: SqliteDatabase): string | null {
  return sqliteGetActivePointer(db)?.generationId ?? null;
}

export function sqliteGetRecord(
  db: SqliteDatabase,
  generationId: string,
  source: string,
  recordId: string,
): GenerationKnowledgeRecord | null {
  const row = sqliteQueryRow(
    db,
    'SELECT record FROM knowledge_records WHERE generationId = ? AND source = ? AND id = ? LIMIT 1',
    [generationId, source, recordId],
  );
  return row ? sqliteDeserializeRecord(row.record, generationId) : null;
}

export function sqliteGetRecordsByIds(
  db: SqliteDatabase,
  generationId: string,
  ids: unknown,
  { source = 'learned' }: { source?: string } = {},
): GenerationKnowledgeRecord[] {
  if (!Array.isArray(ids)) throw new TypeError('ids must be an array.');
  requireNonEmptyString(source, 'source');
  const uniqueIds = [...new Set((ids as unknown[]).map((id) => requireNonEmptyString(id, 'recordId')))];
  if (!uniqueIds.length) return [];
  const statement = db.prepare(
    'SELECT record FROM knowledge_records WHERE generationId = ? AND source = ? AND id = ? LIMIT 1'
  );
  const records: GenerationKnowledgeRecord[] = [];
  try {
    for (const id of uniqueIds) {
      statement.bind([generationId, source, id]);
      if (statement.step()) {
        const row = statement.get({});
        const record = row ? sqliteDeserializeRecord(row.record, generationId) : null;
        if (record) records.push(record);
      }
      statement.reset();
    }
  } finally {
    statement.finalize();
  }
  return records;
}

export function sqliteCountRecords(
  db: SqliteDatabase,
  generationId: string,
  source: string | null = null,
): number {
  if (source !== null) assertValidKnowledgeSource(source);
  if (source !== null) {
    const row = sqliteQueryRow(
      db,
      'SELECT COUNT(*) AS total FROM knowledge_records WHERE generationId = ? AND source = ?',
      [generationId, source],
    );
    return Number(row?.total ?? 0);
  }
  const row = sqliteQueryRow(
    db,
    'SELECT COUNT(*) AS total FROM knowledge_records WHERE generationId = ?',
    [generationId],
  );
  return Number(row?.total ?? 0);
}

interface SqlitePageResult {
  records: GenerationKnowledgeRecord[];
  nextCursor: string | null;
  hasMore: boolean;
  limit: number;
  generationId: string;
}

function sqliteEmptyPage(limit: number, generationId: string): SqlitePageResult {
  return { records: [], nextCursor: null, hasMore: false, limit, generationId };
}

function sqliteLookupCount(
  db: SqliteDatabase,
  generationId: string,
  tableName: string,
  value: string,
  source: string | null,
): number {
  const row = source === null
    ? sqliteQueryRow(
      db,
      `SELECT COUNT(*) AS total FROM ${tableName} WHERE generationId = ? AND value = ?`,
      [generationId, value],
    )
    : sqliteQueryRow(
      db,
      `SELECT COUNT(*) AS total FROM ${tableName} WHERE generationId = ? AND value = ? AND source = ?`,
      [generationId, value, source],
    );
  return Number(row?.total ?? 0);
}

function sqlitePostingRecords(
  db: SqliteDatabase,
  generationId: string,
  tableName: string,
  value: string,
  source: string | null,
  limit: number,
  { approvedOnly = false }: { approvedOnly?: boolean } = {},
): GenerationKnowledgeRecord[] {
  const rows = source === null
    ? sqliteQueryRows(
      db,
      `SELECT source, recordId FROM ${tableName}
       WHERE generationId = ? AND value = ?
       ORDER BY source, recordId LIMIT ?`,
      [generationId, value, limit],
    )
    : sqliteQueryRows(
      db,
      `SELECT source, recordId FROM ${tableName}
       WHERE generationId = ? AND value = ? AND source = ?
       ORDER BY recordId LIMIT ?`,
      [generationId, value, source, limit],
    );
  const records: GenerationKnowledgeRecord[] = [];
  for (const row of rows) {
    const record = sqliteGetRecord(db, generationId, String(row.source), String(row.recordId));
    if (record && (!approvedOnly || record.status === 'approved')) {
      records.push(record);
      if (records.length >= limit) break;
    }
  }
  return records;
}

/**
 * [SQLITE] Cursor page over records — mirrors GenerationKnowledgeRepository.getPage.
 * Query path scans postings of the rarest token in 256-row batches; the plain
 * path keyset-scans knowledge_records by id. Both hydrate + filter in JS with
 * the same predicates (approvedOnly, categoryId, matchesRecordSearchQuery).
 */
export function sqliteGetPage(
  db: SqliteDatabase,
  generationId: string,
  {
    source = 'learned',
    afterId = null,
    limit = 50,
    approvedOnly = true,
    query = '',
    categoryId = '',
  }: GetPageOptions = {},
): SqlitePageResult {
  assertValidKnowledgeSource(source);
  if (afterId !== null) requireNonEmptyString(afterId, 'afterId');
  if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
    throw new RangeError('limit must be between 1 and 200.');
  }
  const normalizedCategory = normalizeCategoryFilter(categoryId);
  const normalizedQuery = normalizeText(query);
  const foldedQuery = normalizeSearchText(query);
  const matches: GenerationKnowledgeRecord[] = [];
  const accept = (record: GenerationKnowledgeRecord | null): boolean => {
    if (!record) return false;
    if (approvedOnly && record.status !== 'approved') return false;
    if (!matchesRecordCategory(record, normalizedCategory)) return false;
    if (normalizedQuery && !matchesRecordSearchQuery(record, normalizedQuery, foldedQuery)) return false;
    matches.push(record);
    return matches.length > limit;
  };
  const batchSize = 256;

  if (normalizedQuery) {
    const queryTokens = uniqueTrimmedStrings(normalizedQuery.split(' ').filter(Boolean), 12);
    if (!queryTokens.length) return sqliteEmptyPage(limit, generationId);
    const tokenCounts = queryTokens.map((token) => ({
      token,
      count: sqliteLookupCount(db, generationId, 'knowledge_token_lookup', token, source),
    }));
    const rarest = selectRarestKeys(tokenCounts, 1, 'token')[0];
    if (!rarest) return sqliteEmptyPage(limit, generationId);
    let scanAfterId = afterId;
    while (matches.length <= limit) {
      const rows = sqliteQueryRows(
        db,
        `SELECT recordId FROM knowledge_token_lookup
         WHERE generationId = ? AND value = ? AND source = ? AND recordId > ?
         ORDER BY recordId LIMIT ?`,
        [generationId, rarest.token, source, scanAfterId ?? '', batchSize],
      );
      if (!rows.length) break;
      scanAfterId = String(rows[rows.length - 1].recordId);
      for (const row of rows) {
        if (accept(sqliteGetRecord(db, generationId, source, String(row.recordId)))) break;
      }
      if (matches.length > limit || rows.length < batchSize) break;
    }
  } else {
    let scanAfterId = afterId ?? '';
    while (matches.length <= limit) {
      const rows = sqliteQueryRows(
        db,
        `SELECT id, record FROM knowledge_records
         WHERE generationId = ? AND source = ? AND id > ?
         ORDER BY id LIMIT ?`,
        [generationId, source, scanAfterId, batchSize],
      );
      if (!rows.length) break;
      scanAfterId = String(rows[rows.length - 1].id);
      for (const row of rows) {
        if (accept(sqliteDeserializeRecord(row.record, generationId))) break;
      }
      if (matches.length > limit || rows.length < batchSize) break;
    }
  }

  const hasMore = matches.length > limit;
  const pageRecords = hasMore ? matches.slice(0, limit) : matches;
  return {
    records: pageRecords,
    nextCursor: hasMore ? pageRecords.at(-1)?.id ?? null : null,
    hasMore,
    limit,
    generationId,
  };
}

/** [SQLITE] Offset-paginated listing — mirrors GenerationKnowledgeRepository.listRecords. */
export function sqliteListRecords(
  db: SqliteDatabase,
  generationId: string,
  {
    source = 'learned',
    offset = 0,
    limit = 50,
    approvedOnly = true,
    query = '',
  }: ListRecordsOptions = {},
): { records: GenerationKnowledgeRecord[]; total: number; offset: number; limit: number; hasMore: boolean; generationId: string } {
  if (!Number.isInteger(offset) || offset < 0) {
    throw new RangeError('offset must be a non-negative integer.');
  }
  if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
    throw new RangeError('limit must be between 1 and 200.');
  }
  let afterId: string | null = null;
  let matched = 0;
  const records: GenerationKnowledgeRecord[] = [];
  while (true) {
    const page = sqliteGetPage(db, generationId, {
      source,
      afterId,
      limit: 200,
      approvedOnly,
      query,
    });
    for (const record of page.records) {
      if (matched >= offset && records.length < limit) records.push(record);
      matched += 1;
    }
    if (!page.hasMore || !page.nextCursor) break;
    afterId = page.nextCursor;
  }
  return {
    records,
    total: matched,
    offset,
    limit,
    hasMore: offset + records.length < matched,
    generationId,
  };
}

export function sqliteGetVersions(
  db: SqliteDatabase,
  generationId: string,
  source: string,
  recordId: string,
): GenerationVersionRecord[] {
  requireNonEmptyString(source, 'source');
  requireNonEmptyString(recordId, 'recordId');
  const rows = sqliteQueryRows(
    db,
    'SELECT version FROM knowledge_versions WHERE generationId = ? AND source = ? AND recordId = ?',
    [generationId, source, recordId],
  );
  const versions = rows
    .map((row) => sqliteDeserializeJson(row.version, generationId) as GenerationVersionRecord | null)
    .filter((version): version is GenerationVersionRecord => Boolean(version));
  return versions.sort((left, right) =>
    String(left.recordedAt || left.createdAt || '').localeCompare(
      String(right.recordedAt || right.createdAt || '')
    )
  );
}

interface SqliteCursorPage<TRecord, TCursor> {
  records: TRecord[];
  nextCursor: TCursor | null;
  hasMore: boolean;
  limit: number;
  generationId: string;
}

/** [SQLITE] Version history page — mirrors getVersionPage (key [source, recordId, versionId]). */
export function sqliteGetVersionPage(
  db: SqliteDatabase,
  generationId: string,
  { afterKey = null, limit = 200 }: { afterKey?: string[] | null; limit?: number } = {},
): SqliteCursorPage<GenerationVersionRecord, string[]> {
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
    (afterKey !== null && (!Array.isArray(afterKey) || afterKey.length !== 3 ||
      afterKey.some((part) => typeof part !== 'string' || !part)))) {
    throw new RangeError('Invalid generation version page cursor or limit.');
  }
  const rows = afterKey === null
    ? sqliteQueryRows(
      db,
      `SELECT source, recordId, versionId, version FROM knowledge_versions
       WHERE generationId = ? ORDER BY source, recordId, versionId LIMIT ?`,
      [generationId, limit + 1],
    )
    : sqliteQueryRows(
      db,
      `SELECT source, recordId, versionId, version FROM knowledge_versions
       WHERE generationId = ? AND (source, recordId, versionId) > (?, ?, ?)
       ORDER BY source, recordId, versionId LIMIT ?`,
      [generationId, afterKey[0], afterKey[1], afterKey[2], limit + 1],
    );
  const hasMore = rows.length > limit;
  const pageRows = hasMore ? rows.slice(0, limit) : rows;
  const records = pageRows
    .map((row) => sqliteDeserializeJson(row.version, generationId) as GenerationVersionRecord | null)
    .filter((version): version is GenerationVersionRecord => Boolean(version));
  const last = pageRows.at(-1);
  return {
    records,
    nextCursor: hasMore && last
      ? [String(last.source), String(last.recordId), String(last.versionId)]
      : null,
    hasMore,
    limit,
    generationId,
  };
}

/** [SQLITE] Review proposals by status — mirrors getReviewProposals. */
export function sqliteGetReviewProposals(
  db: SqliteDatabase,
  generationId: string,
  { status }: { status?: string } = {},
): GenerationReviewProposal[] {
  if (status !== undefined) requireNonEmptyString(status, 'status');
  const rows = status === undefined
    ? sqliteQueryRows(
      db,
      'SELECT proposal FROM knowledge_reviews WHERE generationId = ?',
      [generationId],
    )
    : sqliteQueryRows(
      db,
      'SELECT proposal FROM knowledge_reviews WHERE generationId = ? AND status = ?',
      [generationId, status],
    );
  const proposals = rows
    .map((row) => sqliteDeserializeJson(row.proposal, generationId) as GenerationReviewProposal | null)
    .filter((proposal): proposal is GenerationReviewProposal => Boolean(proposal));
  return proposals.sort((left, right) =>
    String(left.createdAt || '').localeCompare(String(right.createdAt || ''))
  );
}

/** [SQLITE] Review proposal page — mirrors getReviewPage (key [generationId, proposalId]). */
export function sqliteGetReviewPage(
  db: SqliteDatabase,
  generationId: string,
  { afterId = null, limit = 200 }: { afterId?: string | null; limit?: number } = {},
): SqliteCursorPage<GenerationReviewProposal, string> {
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
    (afterId !== null && (typeof afterId !== 'string' || !afterId))) {
    throw new RangeError('Invalid generation review page cursor or limit.');
  }
  const rows = afterId === null
    ? sqliteQueryRows(
      db,
      `SELECT proposalId, proposal FROM knowledge_reviews
       WHERE generationId = ? ORDER BY proposalId LIMIT ?`,
      [generationId, limit + 1],
    )
    : sqliteQueryRows(
      db,
      `SELECT proposalId, proposal FROM knowledge_reviews
       WHERE generationId = ? AND proposalId > ? ORDER BY proposalId LIMIT ?`,
      [generationId, afterId, limit + 1],
    );
  const hasMore = rows.length > limit;
  const pageRows = hasMore ? rows.slice(0, limit) : rows;
  const records = pageRows
    .map((row) => sqliteDeserializeJson(row.proposal, generationId) as GenerationReviewProposal | null)
    .filter((proposal): proposal is GenerationReviewProposal => Boolean(proposal));
  return {
    records,
    nextCursor: hasMore ? String(pageRows.at(-1)?.proposalId ?? '') || null : null,
    hasMore,
    limit,
    generationId,
  };
}

/** [SQLITE] Lexical candidate search — mirrors searchCandidates (exact + rarest token + alias postings → rankLexicalCandidates). */
export function sqliteSearchCandidates(
  db: SqliteDatabase,
  generationId: string,
  query: string,
  {
    limitPerTerm = 120,
    maxCandidates = 1200,
    maxIndexedTerms = 6,
    source = null,
  }: CandidateSearchOptions = {},
): GenerationKnowledgeRecord[] {
  const normalizedQuery = normalizeText(query);
  if (!normalizedQuery) return [];
  if (source !== null) assertValidKnowledgeSource(source);
  if (!Number.isInteger(limitPerTerm) || limitPerTerm < 1 || limitPerTerm > 5000 ||
    !Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 10000 ||
    !Number.isInteger(maxIndexedTerms) || maxIndexedTerms < 1 || maxIndexedTerms > 12) {
    throw new RangeError('Invalid generation search limits.');
  }
  const queryTokens = uniqueTrimmedStrings(normalizedQuery.split(' ').filter(Boolean), 12);
  const sources = source === null ? [...KNOWLEDGE_SOURCES] : [source];
  const exactGroups = sources.map((recordSource) =>
    sqliteQueryRows(
      db,
      `SELECT record FROM knowledge_records
       WHERE generationId = ? AND normalized_question = ? AND source = ? LIMIT ?`,
      [generationId, normalizedQuery, recordSource, limitPerTerm],
    )
      .map((row) => sqliteDeserializeRecord(row.record, generationId))
      .filter((record): record is GenerationKnowledgeRecord => Boolean(record))
  );
  const tokenCounts = queryTokens.map((token) => ({
    token,
    count: sqliteLookupCount(db, generationId, 'knowledge_token_lookup', token, source),
  }));
  const rarestTokens = selectRarestKeys(tokenCounts, maxIndexedTerms, 'token');
  const tokenGroups = rarestTokens.map(({ token }) =>
    sqlitePostingRecords(db, generationId, 'knowledge_token_lookup', token, source, limitPerTerm));
  const aliasRecords = sqlitePostingRecords(
    db, generationId, 'knowledge_alias_lookup', normalizedQuery, source, limitPerTerm);
  return rankLexicalCandidates([...exactGroups, aliasRecords, ...tokenGroups].flat(), {
    queryTokens,
    normalizedQuery,
    source,
    maxCandidates,
  });
}

function sqliteQueryVectorPostingCandidates(
  db: SqliteDatabase,
  generationId: string,
  {
    tableName,
    keys,
    source = null,
    candidateLimit,
    predicate = null,
  }: {
    tableName: string;
    keys: string[];
    source?: string | null;
    candidateLimit: number;
    predicate?: ((record: GenerationKnowledgeRecord) => boolean) | null;
  },
): GenerationKnowledgeRecord[] {
  const counts = keys.map((key) => ({
    key,
    count: sqliteLookupCount(db, generationId, tableName, key, source),
  }));
  const rarestKeys = selectRarestKeys(counts, 6);
  if (!rarestKeys.length) return [];
  const groups = rarestKeys.map(({ key }) =>
    sqlitePostingRecords(db, generationId, tableName, key, source, candidateLimit));
  return collectUniqueApprovedRecords(groups, source, predicate);
}

/** [SQLITE] Offline vector search — mirrors searchVectors. */
export function sqliteSearchVectors(
  db: SqliteDatabase,
  generationId: string,
  query: string,
  {
    source = null,
    limit = 20,
    candidateLimit = 500,
    minScore = 0.05,
  }: VectorSearchOptions = {},
): KnowledgeSearchResult[] {
  if (typeof query !== 'string' || !query.trim()) return [];
  if (source !== null) assertValidKnowledgeSource(source);
  if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
    !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
    typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
    throw new RangeError('Invalid generation vector search parameters.');
  }
  const queryVector = embedTextOffline(query);
  const vectorKeys = getOfflineVectorKeys(query, 12);
  if (!vectorKeys.length) return [];
  const candidates = sqliteQueryVectorPostingCandidates(db, generationId, {
    tableName: 'knowledge_vector_lookup',
    keys: vectorKeys,
    source,
    candidateLimit,
  });
  if (!candidates.length) return [];
  return rankVectorMatches(
    candidates,
    (record) => cosineSimilarity(queryVector, embedTextOffline(getRecordEmbeddingInput(record))),
    { limit, minScore },
  );
}

/** [SQLITE] Pretrained vector search via persisted SQLite vector postings. */
export function sqliteSearchPretrainedVectors(
  db: SqliteDatabase,
  generationId: string,
  queryVector: Float32Array,
  {
    source = null,
    limit = 20,
    candidateLimit = 500,
    minScore = 0.05,
  }: VectorSearchOptions = {},
): KnowledgeSearchResult[] {
  if (!(queryVector instanceof Float32Array) ||
    queryVector.length !== PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new TypeError('Invalid pretrained query vector.');
  }
  if (source !== null) assertValidKnowledgeSource(source);
  if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
    !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
    typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
    throw new RangeError('Invalid generation pretrained vector search parameters.');
  }
  const cachedHnsw = pretrainedHnswIndexCache.get(`sqlite:${generationId}`);
  if (cachedHnsw?.generationId === generationId && cachedHnsw.index.size > 0) {
    try {
      const keys = cachedHnsw.index.search_keys(queryVector, Math.min(candidateLimit, 1000));
      const idsBySource = new Map<string, string[]>();
      for (const key of keys) {
        const identity = cachedHnsw.keyToRecord.get(key);
        if (!identity || (source !== null && identity.source !== source)) continue;
        const ids = idsBySource.get(identity.source) || [];
        ids.push(identity.id);
        idsBySource.set(identity.source, ids);
      }
      const candidates = [...idsBySource].flatMap(([candidateSource, ids]) =>
        sqliteGetRecordsByIds(db, generationId, ids, { source: candidateSource })
      ).filter((record) => record.pretrainedEmbedding instanceof Int8Array);
      if (candidates.length) {
        return rankVectorMatches(
          candidates,
          (record) => cosineQuantizedEmbedding(record.pretrainedEmbedding as Int8Array, queryVector),
          { limit: Math.max(limit, candidateLimit), minScore },
        ).slice(0, limit).map((result) => ({ ...result, retrievalBackend: 'rust-hnsw' as const }));
      }
    } catch (error) {
      console.warn('Demi: Rust HNSW query failed; falling back to SQLite vector postings.', error);
      disposePretrainedHnswIndexCache(generationId);
    }
  }
  const vectorKeys = pretrainedEmbeddingKeys(queryVector);
  if (!vectorKeys.length) return [];
  const candidates = sqliteQueryVectorPostingCandidates(db, generationId, {
    tableName: 'knowledge_pretrained_vector_lookup',
    keys: vectorKeys,
    source,
    candidateLimit,
    predicate: (record) => record.pretrainedEmbedding instanceof Int8Array,
  });
  if (!candidates.length) return [];
  return rankVectorMatches(
    candidates,
    (record) => cosineQuantizedEmbedding(record.pretrainedEmbedding as Int8Array, queryVector),
    { limit: Math.max(limit, candidateLimit), minScore },
  ).slice(0, limit).map((result) => ({ ...result, retrievalBackend: 'sqlite-posting' as const }));
}

/** [SQLITE] Pretrained vector search by text query — mirrors searchPretrainedKnowledgeVectors. */
export async function sqliteSearchPretrainedKnowledgeVectors(
  db: SqliteDatabase,
  generationId: string,
  query: string,
  options: VectorSearchOptions = {},
): Promise<KnowledgeSearchResult[] | null> {
  const metadata = sqliteGetPretrainedEmbeddingMetadata(db);
  if (!metadata?.ready) return null;
  const [queryVector] = (await embedTextsPretrained([query])) || [];
  if (!queryVector) throw new Error('Pretrained embedding model returned no query vector.');
  return sqliteSearchPretrainedVectors(db, generationId, queryVector, options);
}

/** [SQLITE] Combined vector search — mirrors searchKnowledgeVectors (pretrained first, offline fallback). */
export async function sqliteSearchKnowledgeVectors(
  db: SqliteDatabase,
  generationId: string,
  query: string,
  options: VectorSearchOptions = {},
): Promise<KnowledgeSearchResult[]> {
  const pretrained = await sqliteSearchPretrainedKnowledgeVectors(db, generationId, query, options);
  if (pretrained?.length) return pretrained;
  return sqliteSearchVectors(db, generationId, query, options);
}

/** [SQLITE] Hybrid lexical+vector merge — mirrors searchHybridCandidates. */
export async function sqliteSearchHybridCandidates(
  db: SqliteDatabase,
  generationId: string,
  query: string,
  {
    source = null,
    maxCandidates = 1200,
    limitPerTerm = 120,
    maxIndexedTerms = 6,
    minScore = 0.05,
    pretrainedQueryVector = null,
  }: HybridSearchOptions = {},
): Promise<GenerationKnowledgeRecord[]> {
  if (source !== null) assertValidKnowledgeSource(source);
  if (!Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 10000) {
    throw new RangeError('Invalid generation hybrid candidate limit.');
  }
  const vectorLimit = Math.min(200, maxCandidates);
  const lexicalLimit = Math.max(1, maxCandidates - vectorLimit);
  const candidateLimit = Math.min(1000, Math.max(limitPerTerm, vectorLimit));
  const [lexical, vectorResults] = await Promise.all([
    Promise.resolve(sqliteSearchCandidates(db, generationId, query, {
      source,
      maxCandidates: lexicalLimit,
      limitPerTerm,
      maxIndexedTerms,
    })),
    pretrainedQueryVector instanceof Float32Array
      ? Promise.resolve(sqliteSearchPretrainedVectors(db, generationId, pretrainedQueryVector, {
        source,
        limit: vectorLimit,
        candidateLimit,
        minScore,
      }))
      : sqliteSearchKnowledgeVectors(db, generationId, query, {
        source,
        limit: vectorLimit,
        candidateLimit,
        minScore,
      }),
  ]);
  return mergeHybridRankedCandidates(vectorResults, lexical, maxCandidates);
}

// ---------------------------------------------------------------------------
// [SQLITE] Write-path port: single-record put/delete, source/pack replacement,
// history merge, review proposals and pretrained embedding index maintenance.
// Mirrors GenerationKnowledgeRepository semantics inside BEGIN IMMEDIATE
// transactions guarded by guardGenerationWritableSqlite.
// ---------------------------------------------------------------------------

function sqlitePutVersionRow(
  db: SqliteDatabase,
  generationId: string,
  version: GenerationVersionRecord,
) {
  const statement = db.prepare(
    'INSERT OR REPLACE INTO knowledge_versions(generationId, source, recordId, versionId, version) VALUES (?, ?, ?, ?, ?)'
  );
  try {
    statement.bind([generationId, version.source, version.recordId, version.versionId, JSON.stringify(version)]);
    statement.step();
  } finally {
    statement.reset();
    statement.finalize();
  }
}

function sqliteGetReviewProposal(
  db: SqliteDatabase,
  generationId: string,
  proposalId: string,
): GenerationReviewProposal | null {
  const row = sqliteQueryRow(
    db,
    'SELECT proposal FROM knowledge_reviews WHERE generationId = ? AND proposalId = ? LIMIT 1',
    [generationId, proposalId],
  );
  return row ? sqliteDeserializeJson(row.proposal, generationId) as GenerationReviewProposal | null : null;
}

function sqliteRecordCreatedAt(
  record: GenerationKnowledgeRecord,
  fallbackIso: string,
): string {
  return typeof record.createdAt === 'string'
    ? record.createdAt
    : (typeof record.updatedAt === 'string' ? record.updatedAt : fallbackIso);
}

function snapshotSignature(record: GenerationKnowledgeRecord): string {
  return JSON.stringify(generationRecordSnapshot(record));
}

function findVersionByContentSignature(
  versions: GenerationVersionRecord[],
  signature: string,
  preferredVersionId: string | null = null,
): GenerationVersionRecord | undefined {
  if (preferredVersionId) {
    const preferred = versions.find((version) =>
      version.versionId === preferredVersionId && snapshotSignature(version.content) === signature
    );
    if (preferred) return preferred;
  }
  return versions.find((version) => snapshotSignature(version.content) === signature);
}

function supersedeActiveVersions(
  versions: GenerationVersionRecord[],
  putVersion: (version: GenerationVersionRecord) => void,
) {
  for (const version of versions) {
    if (version.status === 'active') {
      putVersion({ ...version, status: 'superseded' });
    }
  }
}

/**
 * [SQLITE] Mirror of queueGenerationVersionChange: snapshots the before/after
 * record, keeps a superseded base version and appends one active version per
 * accepted mutation. `putVersion` is injected so callers can reuse a prepared
 * statement inside larger write loops.
 */
function sqliteApplyVersionChange(
  db: SqliteDatabase,
  generationId: string,
  source: string,
  recordId: string,
  current: GenerationKnowledgeRecord | null,
  next: GenerationKnowledgeRecord | null,
  putVersion: (version: GenerationVersionRecord) => void = (version) => sqlitePutVersionRow(db, generationId, version),
  existingVersions?: GenerationVersionRecord[],
  {
    now = new Date().toISOString(),
    preferBasedOnVersionId = null,
    createdAtFor = sqliteRecordCreatedAt,
  }: {
    now?: string;
    preferBasedOnVersionId?: string | null;
    createdAtFor?: (record: GenerationKnowledgeRecord, fallbackIso: string) => string;
  } = {},
) {
  const versions = existingVersions ?? sqliteGetVersions(db, generationId, source, recordId);
  const currentSnapshot = current ? generationRecordSnapshot(current) : null;
  const nextSnapshot = next ? generationRecordSnapshot(next) : null;
  const currentSignature = currentSnapshot === null ? null : JSON.stringify(currentSnapshot);
  const nextSignature = nextSnapshot === null ? null : JSON.stringify(nextSnapshot);
  let baseVersion = currentSignature === null
    ? null
    : findVersionByContentSignature(versions, currentSignature, preferBasedOnVersionId);

  if (current && !baseVersion) {
    baseVersion = {
      generationId,
      source,
      recordId: current.id,
      versionId: createUniqueId(),
      content: currentSnapshot as GenerationKnowledgeRecord,
      createdAt: createdAtFor(current, now),
      recordedAt: getNextMonotonicVersionTimestamp(versions, now),
      status: 'superseded',
    };
    putVersion(baseVersion);
    versions.push(baseVersion);
  }

  if (currentSignature === nextSignature) return;
  supersedeActiveVersions(versions, putVersion);
  if (next) {
    putVersion({
      generationId,
      source,
      recordId: next.id,
      versionId: createUniqueId(),
      content: nextSnapshot as GenerationKnowledgeRecord,
      createdAt: createdAtFor(next, now),
      recordedAt: getNextMonotonicVersionTimestamp(versions, now),
      status: 'active',
      ...(baseVersion?.versionId ? { basedOnVersionId: baseVersion.versionId } : {}),
    });
  }
}

interface SqliteRecordWriter {
  upsert(record: GenerationKnowledgeRecord): void;
  remove(source: string, recordId: string): void;
  putVersion(version: GenerationVersionRecord): void;
  putReview(proposal: GenerationReviewProposal): void;
  finalize(): void;
}

/**
 * [SQLITE] Prepared-statement writer for one generation: canonical record row
 * (JSON + normalized_question + pretrained_embedding BLOB), FTS5 row, derived
 * lookup postings, version rows and review rows. Callers must wrap mutations
 * in sqliteTransaction and finalize() afterwards.
 */
function createSqliteRecordWriter(
  db: SqliteDatabase,
  generationId: string,
  { skipLookupDeletes = false }: { skipLookupDeletes?: boolean } = {},
): SqliteRecordWriter {
  let insertRecord: SqliteStatement | null = null;
  let deleteRecordRow: SqliteStatement | null = null;
  const lookupStatements = new Map<string, { remove: SqliteStatement | null; insert: SqliteStatement }>();
  let ftsDelete: SqliteStatement | null = null;
  let ftsInsert: SqliteStatement | null = null;
  let insertVersion: SqliteStatement | null = null;
  let upsertReview: SqliteStatement | null = null;

  const finalizeStatements = () => {
    insertRecord?.finalize();
    deleteRecordRow?.finalize();
    ftsDelete?.finalize();
    ftsInsert?.finalize();
    insertVersion?.finalize();
    upsertReview?.finalize();
    for (const statements of lookupStatements.values()) {
      statements.remove?.finalize();
      statements.insert.finalize();
    }
  };

  try {
    insertRecord = db.prepare(
      'INSERT OR REPLACE INTO knowledge_records(generationId, source, id, record, normalized_question, pretrained_embedding) VALUES (?, ?, ?, ?, ?, ?)'
    );
    deleteRecordRow = db.prepare(
      'DELETE FROM knowledge_records WHERE generationId = ? AND source = ? AND id = ?'
    );
    for (const [storeName, tableName] of Object.entries(SQLITE_LOOKUP_TABLES)) {
      const remove = skipLookupDeletes
        ? null
        : db.prepare(`DELETE FROM ${tableName} WHERE generationId = ? AND source = ? AND recordId = ?`);
      let insert: SqliteStatement;
      try {
        insert = db.prepare(`INSERT OR REPLACE INTO ${tableName}(generationId, value, source, recordId) VALUES (?, ?, ?, ?)`);
      } catch (error) {
        remove?.finalize();
        throw error;
      }
      lookupStatements.set(storeName, { remove, insert });
    }
    const ftsAvailable = sqliteTableExists(db, 'knowledge_fts');
    ftsDelete = ftsAvailable && !skipLookupDeletes
      ? db.prepare('DELETE FROM knowledge_fts WHERE generation_id = ? AND source = ? AND record_id = ?')
      : null;
    ftsInsert = ftsAvailable
      ? db.prepare('INSERT INTO knowledge_fts(generation_id, source, record_id, question, answer, keywords) VALUES (?, ?, ?, ?, ?, ?)')
      : null;
    insertVersion = db.prepare(
      'INSERT OR REPLACE INTO knowledge_versions(generationId, source, recordId, versionId, version) VALUES (?, ?, ?, ?, ?)'
    );
    upsertReview = db.prepare(
      'INSERT OR REPLACE INTO knowledge_reviews(generationId, proposalId, status, proposal) VALUES (?, ?, ?, ?)'
    );
  } catch (error) {
    finalizeStatements();
    throw error;
  }

  const activeInsertRecord = insertRecord;
  const activeDeleteRecordRow = deleteRecordRow;
  const activeFtsDelete = ftsDelete;
  const activeFtsInsert = ftsInsert;
  const activeInsertVersion = insertVersion;
  const activeUpsertReview = upsertReview;

  const deletePostings = (source: string, recordId: string) => {
    for (const statements of lookupStatements.values()) {
      if (!statements.remove) continue;
      statements.remove.bind([generationId, source, recordId]);
      statements.remove.step();
      statements.remove.reset();
    }
    if (activeFtsDelete) {
      activeFtsDelete.bind([generationId, source, recordId]);
      activeFtsDelete.step();
      activeFtsDelete.reset();
    }
  };

  return {
    upsert(record) {
      disposePretrainedHnswIndexCache(generationId);
      const embedding = record.pretrainedEmbedding;
      activeInsertRecord.bind([
        generationId,
        record.source,
        record.id,
        sqliteSerializeRecord(record),
        typeof record.normalizedQuestion === 'string' ? record.normalizedQuestion : null,
        embedding ?? null,
      ]);
      activeInsertRecord.step();
      activeInsertRecord.reset();
      if (!skipLookupDeletes) {
        deletePostings(record.source, record.id);
      }
      if (activeFtsInsert) {
        activeFtsInsert.bind([
          generationId,
          record.source,
          record.id,
          record.normalizedQuestion || record.question || '',
          record.answer || '',
          (record.keywords || []).join(' '),
        ]);
        activeFtsInsert.step();
        activeFtsInsert.reset();
      }
      const postings = buildGenerationIndexRows(record, { generationId });
      for (const storeName of Object.keys(SQLITE_LOOKUP_TABLES)) {
        const statements = lookupStatements.get(storeName);
        if (!statements) continue;
        for (const row of postings[storeName] || []) {
          statements.insert.bind([generationId, row.value, row.source, row.recordId]);
          statements.insert.step();
          statements.insert.reset();
        }
      }
    },
    remove(source, recordId) {
      disposePretrainedHnswIndexCache(generationId);
      activeDeleteRecordRow.bind([generationId, source, recordId]);
      activeDeleteRecordRow.step();
      activeDeleteRecordRow.reset();
      deletePostings(source, recordId);
    },
    putVersion(version) {
      activeInsertVersion.bind([
        generationId,
        version.source,
        version.recordId,
        version.versionId,
        JSON.stringify(version),
      ]);
      activeInsertVersion.step();
      activeInsertVersion.reset();
    },
    putReview(proposal) {
      activeUpsertReview.bind([
        generationId,
        proposal.proposalId,
        proposal.status,
        JSON.stringify(proposal),
      ]);
      activeUpsertReview.step();
      activeUpsertReview.reset();
    },
    finalize: finalizeStatements,
  };
}

function sqliteGuardActiveWrite(db: SqliteDatabase, generationId: string, pointerRevision: number) {
  guardGenerationWritableSqlite(db, {
    generationId,
    allowActiveWrites: true,
    expectedPointerRevision: pointerRevision,
  });
}

/**
 * Runs `work` inside one BEGIN IMMEDIATE transaction guarded by `guard`,
 * with a prepared SqliteRecordWriter whose statements are finalized
 * afterwards. Collapses the writer+transaction+guard boilerplate shared by
 * every active-generation write path.
 */
function withSqliteRecordWriterTx<T>(
  db: SqliteDatabase,
  generationId: string,
  guard: () => void,
  work: (writer: SqliteRecordWriter) => T,
): T {
  const writer = createSqliteRecordWriter(db, generationId);
  try {
    return sqliteTransaction(db, () => {
      guard();
      return work(writer);
    });
  } finally {
    writer.finalize();
  }
}

/** Attaches cached pretrained embeddings to records that lack one. */
async function attachSqlitePretrainedEmbeddings(
  db: SqliteDatabase,
  records: GenerationKnowledgeRecord[],
  rawVectorsOut?: Map<string, Float32Array>,
): Promise<void> {
  const missing = records.filter((record) => !record.pretrainedEmbedding);
  if (!missing.length) return;
  const metadata = sqliteGetPretrainedEmbeddingMetadata(db);
  if (!metadata?.ready) return;
  await attachCachedPretrainedEmbeddingsInBatches(
    missing,
    () => Promise.resolve(metadata),
    getRecordEmbeddingInput,
    16,
    rawVectorsOut,
  );
}

/** Runs a SELECT returning a `record` JSON column and deserializes each row. */
function sqliteQueryRecords(
  db: SqliteDatabase,
  sql: string,
  params: SqliteBindable[],
  generationId: string,
): GenerationKnowledgeRecord[] {
  return sqliteQueryRows(db, sql, params)
    .map((row) => sqliteDeserializeRecord(row.record, generationId))
    .filter((record): record is GenerationKnowledgeRecord => Boolean(record));
}

function sqliteCanonicalJsonEquals(left: unknown, right: unknown): boolean {
  return JSON.stringify(canonicalizeValue(left)) === JSON.stringify(canonicalizeValue(right));
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.putRecord (single upsert + version trail). */
export async function sqlitePutKnowledgeRecord(
  db: SqliteDatabase,
  record: KnowledgeRecordInput,
  { source = 'learned' }: { source?: string } = {},
): Promise<GenerationKnowledgeRecord> {
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('record must be an object.');
  }
  assertValidKnowledgeSource(source);
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  const normalized = normalizeGenerationRecord(record, source, record.id);
  const canonical: GenerationKnowledgeRecord = { ...normalized, generationId, source };
  const recordId = canonical.id;

  await attachSqlitePretrainedEmbeddings(db, [canonical]);

  let nextRecord = canonical;
  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointer.revision),
    (writer) => {
      const current = sqliteGetRecord(db, generationId, source, recordId);
      nextRecord = preserveEmbeddingIfUnchanged(current, canonical);
      sqliteApplyVersionChange(
        db, generationId, source, recordId, current, nextRecord,
        (version) => writer.putVersion(version),
      );
      writer.upsert(nextRecord);
    },
  );
  return nextRecord;
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.deleteRecord. */
export function sqliteDeleteKnowledgeRecord(
  db: SqliteDatabase,
  source: string,
  recordId: string,
): boolean {
  requireNonEmptyString(source, 'source');
  assertValidKnowledgeSource(source);
  requireNonEmptyString(recordId, 'recordId');
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointer.revision),
    (writer) => {
      const versions = sqliteGetVersions(db, generationId, source, recordId);
      supersedeActiveVersions(versions, (version) => writer.putVersion(version));
      writer.remove(source, recordId);
    },
  );
  return true;
}

async function sqliteReplaceRecordsByIndex(
  db: SqliteDatabase,
  generationId: string,
  pointerRevision: number,
  kind: 'source' | 'pack',
  key: string,
  records: unknown,
  source: string,
  { prenormalized = false }: { prenormalized?: boolean } = {},
): Promise<{ written: number }> {
  if (!Array.isArray(records)) throw new TypeError('records must be an array.');
  const inputRecords = records as KnowledgeRecordInput[];
  const seen = new Set<string>();
  const canonicalList: GenerationKnowledgeRecord[] = [];
  for (const record of inputRecords) {
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new TypeError('Every replacement record must be an object.');
    }
    if (prenormalized) {
      canonicalList.push(
        (record.generationId === generationId && record.source === source
          ? record
          : { ...record, generationId, source }) as GenerationKnowledgeRecord
      );
      continue;
    }
    const normalized = normalizeGenerationRecord(record, source, record.id);
    const recordId = normalized.id;
    if (seen.has(recordId)) {
      throw new Error(`Duplicate record identity in replacement: ${recordId}.`);
    }
    seen.add(recordId);
    canonicalList.push({ ...normalized, generationId, source });
  }

  await attachSqlitePretrainedEmbeddings(db, canonicalList);

  const currentRowsSql = kind === 'source'
    ? 'SELECT record FROM knowledge_records WHERE generationId = ? AND source = ?'
    : `SELECT record FROM knowledge_records
       WHERE generationId = ? AND source = 'pack' AND json_extract(record, '$.packId') = ?`;
  const currentRecords = sqliteQueryRecords(db, currentRowsSql, [generationId, key], generationId);
  const currentById = new Map(currentRecords.map((record) => [record.id, record]));
  const nextById = new Map(canonicalList.map((record) => [record.id, record]));
  const recordIds = new Set([...currentById.keys(), ...nextById.keys()]);

  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointerRevision),
    (writer) => {
      for (const id of recordIds) {
        const current = currentById.get(id) || null;
        const next = nextById.get(id) || null;
        const versions = sqliteGetVersions(db, generationId, source, id);
        sqliteApplyVersionChange(
          db, generationId, source, id, current, next,
          (version) => writer.putVersion(version),
          versions,
        );
        if (next) {
          writer.upsert(next);
        } else {
          writer.remove(source, id);
        }
      }
    },
  );
  return { written: canonicalList.length };
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.replaceSource. */
export async function sqliteReplaceKnowledgeSource(
  db: SqliteDatabase,
  source: string,
  records: unknown,
  { prenormalized = false }: { prenormalized?: boolean } = {},
): Promise<{ written: number }> {
  assertValidKnowledgeSource(source);
  const pointer = sqliteEnsureActiveGeneration(db);
  return sqliteReplaceRecordsByIndex(
    db, pointer.generationId, pointer.revision, 'source', source, records, source, { prenormalized },
  );
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.replacePack. */
export async function sqliteReplaceKnowledgePack(
  db: SqliteDatabase,
  packId: string,
  records: unknown,
  { prenormalized = false }: { prenormalized?: boolean } = {},
): Promise<{ packId: string; written: number }> {
  if (typeof packId !== 'string' || !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(packId)) {
    throw new Error('Invalid knowledge pack ID.');
  }
  if (!Array.isArray(records)) throw new TypeError('records must be an array.');
  const inputRecords = records as KnowledgeRecordInput[];
  const prepared = prenormalized
    ? inputRecords
    : inputRecords.map((record) => {
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new TypeError('Every replacement record must be an object.');
      }
      return { ...record, packId };
    });
  const pointer = sqliteEnsureActiveGeneration(db);
  const result = await sqliteReplaceRecordsByIndex(
    db, pointer.generationId, pointer.revision, 'pack', packId, prepared, 'pack', { prenormalized },
  );
  return { packId, written: result.written };
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.removePack. */
export function sqliteRemoveKnowledgePack(db: SqliteDatabase, packId: string): boolean {
  if (typeof packId !== 'string' || !packId.trim()) return false;
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  const currentRecords = sqliteQueryRecords(
    db,
    `SELECT record FROM knowledge_records
     WHERE generationId = ? AND source = 'pack' AND json_extract(record, '$.packId') = ?`,
    [generationId, packId],
    generationId,
  );
  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointer.revision),
    (writer) => {
      for (const record of currentRecords) {
        const versions = sqliteGetVersions(db, generationId, 'pack', record.id);
        supersedeActiveVersions(versions, (version) => writer.putVersion(version));
        writer.remove('pack', record.id);
      }
    },
  );
  return true;
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.mergeHistory. */
export function sqliteMergeKnowledgeHistory(
  db: SqliteDatabase,
  { versions = [], reviews = [] }: KnowledgeHistoryInput = {},
): boolean {
  if (!hasValidKnowledgeHistoryEntries(versions, reviews)) {
    throw new TypeError('Generation history is invalid.');
  }
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointer.revision),
    (writer) => {
      for (const version of versions) {
        const input = version as GenerationVersionRecord;
        const source = requireNonEmptyString(input.source, 'version.source');
        const recordId = requireNonEmptyString(input.recordId, 'version.recordId');
        const versionId = requireNonEmptyString(input.versionId, 'version.versionId');
        const prepared = { ...input, generationId, source, recordId, versionId };
        const existing = sqliteQueryRow(
          db,
          'SELECT version FROM knowledge_versions WHERE generationId = ? AND source = ? AND recordId = ? AND versionId = ? LIMIT 1',
          [generationId, source, recordId, versionId],
        );
        if (!existing) {
          writer.putVersion(prepared);
          continue;
        }
        const parsed = sqliteDeserializeJson(existing.version, generationId);
        if (!sqliteCanonicalJsonEquals(parsed, prepared)) {
          throw new Error('Conflicting version record during history merge.');
        }
      }
      for (const proposal of reviews) {
        const input = proposal as GenerationReviewProposal;
        const proposalId = requireNonEmptyString(input.proposalId, 'proposal.proposalId');
        const status = requireNonEmptyString(input.status, 'proposal.status');
        const prepared = { ...input, generationId, proposalId, status };
        const existing = sqliteQueryRow(
          db,
          'SELECT proposalId FROM knowledge_reviews WHERE generationId = ? AND proposalId = ? LIMIT 1',
          [generationId, proposalId],
        );
        if (!existing) {
          writer.putReview(prepared);
        }
      }
    },
  );
  return true;
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.createReviewProposal. */
export function sqliteCreateKnowledgeReviewProposal(
  db: SqliteDatabase,
  {
    recordId,
    source = 'learned',
    proposedRecord,
    similarity,
  }: CreateReviewProposalOptions,
): GenerationReviewProposal {
  requireNonEmptyString(recordId, 'recordId');
  assertValidKnowledgeSource(source);
  if (!proposedRecord || typeof proposedRecord !== 'object' || Array.isArray(proposedRecord)) {
    throw new TypeError('proposedRecord must be an object.');
  }
  if (proposedRecord.source !== undefined && proposedRecord.source !== source) {
    throw new TypeError('proposedRecord.source does not match source.');
  }
  if (proposedRecord.id !== undefined && proposedRecord.id !== recordId) {
    throw new TypeError('proposedRecord.id does not match recordId.');
  }
  const normalizedProposal = normalizeGenerationRecord({
    ...proposedRecord,
    id: recordId,
  }, source, recordId);
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  let createdProposal: GenerationReviewProposal | undefined;
  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointer.revision),
    (writer) => {
      const current = sqliteGetRecord(db, generationId, source, recordId);
      if (!current) {
        throw new Error('Cannot create proposal for missing record.');
      }
      const versions = sqliteGetVersions(db, generationId, source, recordId);
      const currentSignature = snapshotSignature(current);
      let base = findVersionByContentSignature(versions, currentSignature);
      if (!base) {
        const now = new Date().toISOString();
        base = {
          generationId,
          source,
          recordId,
          versionId: createUniqueId(),
          content: generationRecordSnapshot(current) as GenerationKnowledgeRecord,
          createdAt: sqliteRecordCreatedAt(current, now),
          recordedAt: getNextMonotonicVersionTimestamp(versions, now),
          status: 'active',
        };
        writer.putVersion(base);
      }
      createdProposal = {
        proposalId: createUniqueId('review'),
        generationId,
        source,
        recordId,
        originalRecord: current,
        proposedRecord: normalizedProposal,
        basedOnVersionId: base.versionId,
        similarity: Number.isFinite(similarity) ? similarity as number : null,
        status: 'pending_review',
        createdAt: new Date().toISOString(),
      };
      writer.putReview(createdProposal);
    },
  );
  return createdProposal as GenerationReviewProposal;
}

/** [SQLITE] Mirror of updateReviewStatus for the reject path. */
function sqliteRejectKnowledgeReviewProposal(
  db: SqliteDatabase,
  generationId: string,
  pointerRevision: number,
  proposalId: string,
): { status: 'rejected' } {
  const reviewedAt = new Date().toISOString();
  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointerRevision),
    (writer) => {
      const proposal = sqliteGetReviewProposal(db, generationId, proposalId);
      if (!proposal || proposal.status !== 'pending_review') {
        throw new Error('Review proposal is not pending.');
      }
      writer.putReview({ ...proposal, status: 'rejected', reviewedAt });
    },
  );
  return { status: 'rejected' };
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.acceptReviewProposal. */
async function sqliteAcceptKnowledgeReviewProposal(
  db: SqliteDatabase,
  generationId: string,
  pointerRevision: number,
  proposalId: string,
): Promise<ReviewResolution> {
  const reviewedAt = new Date().toISOString();
  if (!Number.isFinite(Date.parse(reviewedAt))) {
    throw new TypeError('reviewedAt must be a valid date string.');
  }

  // Precompute the optional pretrained embedding outside the write transaction.
  let precomputedAccepted: GenerationKnowledgeRecord | null = null;
  const initialProposal = sqliteGetReviewProposal(db, generationId, proposalId);
  if (initialProposal && initialProposal.status === 'pending_review' &&
    typeof initialProposal.source === 'string' && initialProposal.source &&
    typeof initialProposal.recordId === 'string' && initialProposal.recordId &&
    initialProposal.proposedRecord && typeof initialProposal.proposedRecord === 'object' &&
    !Array.isArray(initialProposal.proposedRecord)) {
    precomputedAccepted = {
      ...normalizeGenerationRecord({
        ...initialProposal.proposedRecord,
        id: initialProposal.recordId,
        status: 'approved',
        updatedAt: reviewedAt,
      }, initialProposal.source, initialProposal.recordId),
      generationId,
    };
    const metadata = sqliteGetPretrainedEmbeddingMetadata(db);
    if (metadata?.ready) {
      await attachCachedPretrainedEmbeddingsInBatches(
        [precomputedAccepted],
        () => Promise.resolve(metadata),
        getRecordEmbeddingInput,
        16,
      );
    }
  }

  let resolution: ReviewResolution | undefined;
  withSqliteRecordWriterTx(
    db,
    generationId,
    () => sqliteGuardActiveWrite(db, generationId, pointerRevision),
    (writer) => {
      const proposal = sqliteGetReviewProposal(db, generationId, proposalId);
      if (!proposal || proposal.status !== 'pending_review') {
        throw new Error('Review proposal is not pending.');
      }
      if (typeof proposal.source !== 'string' || !proposal.source ||
        typeof proposal.recordId !== 'string' || !proposal.recordId) {
        throw new Error('Review proposal identity is invalid.');
      }
      const source = proposal.source;
      const recordId = proposal.recordId;
      const current = sqliteGetRecord(db, generationId, source, recordId);
      const originalSnapshot = generationRecordSnapshot(proposal.originalRecord);
      if (!current ||
        JSON.stringify(generationRecordSnapshot(current)) !== JSON.stringify(originalSnapshot)) {
        writer.putReview({ ...proposal, status: 'stale', reviewedAt });
        resolution = { status: 'stale' };
        return;
      }

      const proposed = proposal.proposedRecord;
      if (!proposed || typeof proposed !== 'object' || Array.isArray(proposed) ||
        (proposed.source !== undefined && proposed.source !== source) ||
        (proposed.id !== undefined && proposed.id !== recordId)) {
        throw new Error('Proposed record payload is invalid.');
      }

      const acceptedRecord = preserveEmbeddingIfUnchanged(
        current,
        precomputedAccepted || {
          ...normalizeGenerationRecord({
            ...proposed,
            id: recordId,
            status: 'approved',
            updatedAt: reviewedAt,
          }, source, recordId),
          generationId,
        },
      );
      const versions = sqliteGetVersions(db, generationId, source, recordId);
      sqliteApplyVersionChange(
        db, generationId, source, recordId, current, acceptedRecord,
        (version) => writer.putVersion(version),
        versions,
        {
          now: reviewedAt,
          preferBasedOnVersionId: proposal.basedOnVersionId ?? null,
          createdAtFor: (record, fallback) =>
            typeof record.createdAt === 'string' ? record.createdAt : fallback,
        },
      );

      writer.upsert(acceptedRecord);
      writer.putReview({ ...proposal, status: 'accepted', reviewedAt });
      resolution = { status: 'accepted', record: acceptedRecord };
    },
  );
  return resolution as ReviewResolution;
}

/** [SQLITE] Mirror of resolveKnowledgeReviewProposal (accept/reject dispatch). */
export async function sqliteResolveKnowledgeReviewProposal(
  db: SqliteDatabase,
  proposalId: string,
  decision: string,
): Promise<ReviewResolution | { status: 'rejected' } | undefined> {
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  if (decision === 'accept') {
    return sqliteAcceptKnowledgeReviewProposal(db, generationId, pointer.revision, proposalId);
  }
  if (decision === 'reject') {
    return sqliteRejectKnowledgeReviewProposal(db, generationId, pointer.revision, proposalId);
  }
  throw new TypeError('Review decision must be accept or reject.');
}

/**
 * [SQLITE] Iterates every record page of a generation, one KNOWLEDGE_SOURCES
 * bucket at a time. Shared pagination policy for the embedding rebuild/clear
 * sweeps: bounded pages, stalled-cursor guard, and a hard stop when the store
 * reports no more rows.
 */
async function forEachSqliteRecordPage(
  db: SqliteDatabase,
  generationId: string,
  batchSize: number,
  visit: (page: SqlitePageResult) => Promise<void> | void,
): Promise<void> {
  for (const source of KNOWLEDGE_SOURCES) {
    let afterId: string | null = null;
    while (true) {
      const page = sqliteGetPage(db, generationId, {
        source,
        afterId,
        limit: Math.min(batchSize, 200),
        approvedOnly: false,
      });
      if (!page.records.length) break;
      await visit(page);
      // [EDGE-CASE] A stalled cursor (nextCursor identical to the cursor just
      // consumed) would re-read the same page forever; stop paginating.
      const previousCursor: string | null = afterId;
      afterId = page.nextCursor;
      if ((afterId !== null && afterId === previousCursor) || !page.hasMore || !afterId) break;
    }
  }
}

/** [SQLITE] Mirror of rebuildPretrainedEmbeddingIndex. */
export async function sqliteRebuildPretrainedEmbeddingIndex(
  db: SqliteDatabase,
  {
    batchSize = 32,
    onProgress,
  }: RebuildPretrainedEmbeddingOptions = {},
): Promise<{
    processed: number;
    total: number;
    skipped: number;
    hnswIndexed: number;
    hnswError?: string;
  }> {
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 128) {
    throw new RangeError('batchSize must be between 1 and 128.');
  }
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  const barrier = sqliteGetMetadataValue(db, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  if (isWriteBarrierActive(barrier)) {
    throw new Error('Knowledge writes are paused for a generation migration.');
  }
  disposePretrainedHnswIndexCache(generationId);
  const wasm = await loadDemiWasm();
  const HnswIndex = wasm?.DemiHnswIndex;
  let hnswIndex: DemiHnswIndexHandle | null = null;
  let hnswError: string | undefined;
  if (HnswIndex) {
    try {
      hnswIndex = new HnswIndex(PRETRAINED_EMBEDDING_DIMENSIONS);
    } catch (error) {
      hnswError = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
      console.warn('Demi: Rust HNSW initialization failed; retaining SQLite vector postings.', error);
    }
  } else if (wasm) {
    hnswError = 'The Rust/WASM package does not export DemiHnswIndex.';
    console.warn(`Demi: ${hnswError} SQLite vector postings remain enabled.`);
  }
  let nextHnswKey = 1;
  const hnswKeyToRecord = new Map<number, { id: string; source: string }>();
  const total = sqliteCountRecords(db, generationId);
  let processed = 0;
  let skipped = 0;
  const writer = createSqliteRecordWriter(db, generationId);
  try {
    await forEachSqliteRecordPage(db, generationId, batchSize, async (page) => {
      const vectors = await embedTextsPretrained(page.records.map(getRecordEmbeddingInput));
      if (!vectors) {
        throw new Error('Pretrained embedding model is not available in the browser cache.');
      }
      const pendingHnswAdds: Array<{
        snapshot: GenerationKnowledgeRecord;
        vector: Float32Array;
      }> = [];
      sqliteTransaction(db, () => {
        sqliteGuardActiveWrite(db, generationId, pointer.revision);
        for (let index = 0; index < page.records.length; index += 1) {
          const snapshot = page.records[index];
          const vector = vectors[index];
          if (!vector) throw new Error('Pretrained embedding batch returned an incomplete page.');
          const embeddingFields = {
            pretrainedEmbedding: quantizePretrainedEmbedding(vector),
            pretrainedVectorKeys: pretrainedEmbeddingKeys(vector),
            pretrainedEmbeddingVersion: PRETRAINED_EMBEDDING_VERSION,
          };
          const current = sqliteGetRecord(db, generationId, snapshot.source, snapshot.id);
          const updated = mergePretrainedEmbeddingSnapshot(
            current,
            snapshot,
            embeddingFields,
          ) as GenerationKnowledgeRecord | null;
          if (!updated) {
            skipped += 1;
            continue;
          }
          writer.upsert(updated);
          if (hnswIndex) pendingHnswAdds.push({ snapshot, vector });
          processed += 1;
        }
      });
      if (hnswIndex) {
        for (const item of pendingHnswAdds) {
          try {
            if (nextHnswKey > 0xffff_ffff) {
              throw new RangeError('Rust HNSW keys exceed the unsigned 32-bit range.');
            }
            const key = nextHnswKey;
            nextHnswKey += 1;
            hnswIndex.add(key, item.vector);
            hnswKeyToRecord.set(key, { id: item.snapshot.id, source: item.snapshot.source });
          } catch (error) {
            hnswError = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
            console.warn('Demi: Rust HNSW insertion failed; using SQLite vector postings.', error);
            hnswIndex.free();
            hnswIndex = null;
            hnswKeyToRecord.clear();
            break;
          }
        }
      }
      if (typeof onProgress === 'function') onProgress({ processed, total, skipped });
    });
  } finally {
    writer.finalize();
  }
  if (hnswIndex && hnswIndex.size > 0) {
    pretrainedHnswIndexCache.set(`sqlite:${generationId}`, {
      index: hnswIndex,
      keyToRecord: hnswKeyToRecord,
      generationId,
    });
  } else {
    hnswIndex?.free();
  }
  return {
    processed,
    total,
    skipped,
    hnswIndexed: hnswIndex?.size ?? 0,
    ...(hnswError ? { hnswError } : {}),
  };
}

/** [SQLITE] Mirror of clearPretrainedEmbeddingIndex. */
export async function sqliteClearPretrainedEmbeddingIndex(
  db: SqliteDatabase,
  {
    batchSize = 250,
    onProgress,
  }: ClearPretrainedEmbeddingOptions = {},
): Promise<{ processed: number; total: number }> {
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
    throw new RangeError('batchSize must be between 1 and 1000.');
  }
  const pointer = sqliteEnsureActiveGeneration(db);
  const generationId = pointer.generationId;
  const barrier = sqliteGetMetadataValue(db, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  if (isWriteBarrierActive(barrier)) {
    throw new Error('Knowledge writes are paused for a generation migration.');
  }
  disposePretrainedHnswIndexCache(generationId);
  const total = sqliteCountRecords(db, generationId);
  sqliteSetMetadataValue(db, 'pretrained-embedding-v1', { ready: false, indexed: 0 });
  let processed = 0;
  const writer = createSqliteRecordWriter(db, generationId);
  try {
    await forEachSqliteRecordPage(db, generationId, batchSize, (page) => {
      sqliteTransaction(db, () => {
        sqliteGuardActiveWrite(db, generationId, pointer.revision);
        for (const snapshot of page.records) {
          const current = sqliteGetRecord(db, generationId, snapshot.source, snapshot.id);
          if (!current) continue;
          const cleared = { ...current } as Record<string, unknown>;
          delete cleared.pretrainedEmbedding;
          delete cleared.pretrainedVectorKeys;
          delete cleared.pretrainedEmbeddingVersion;
          writer.upsert(cleared as GenerationKnowledgeRecord);
        }
      });
      processed += page.records.length;
      if (typeof onProgress === 'function') onProgress({ processed, total });
    });
  } finally {
    writer.finalize();
  }
  sqliteDeleteMetadataValue(db, 'pretrained-embedding-v1');
  return { processed, total };
}

/** [SQLITE] Mirror of GenerationLifecycleManager.listGenerations. */
export function sqliteListGenerations(db: SqliteDatabase): GenerationManifest[] {
  const rows = sqliteQueryRows(db, 'SELECT * FROM knowledge_generations', []);
  return rows
    .map((row) => sqliteManifestFromRow(row))
    .sort((left, right) =>
      String(left.createdAt || '').localeCompare(String(right.createdAt || ''))
    );
}

/** [SQLITE] Mirror of GenerationLifecycleManager.verifyGenerationIntegrity. */
export function sqliteVerifyGeneration(
  db: SqliteDatabase,
  generationId: string,
  { verifyChecksum = true }: { verifyChecksum?: boolean } = {},
): SqliteGenerationHealth {
  return sqliteVerifyGenerationIntegrity(db, generationId, { verifyChecksum });
}

/** [SQLITE] Mirror of GenerationLifecycleManager.deleteGeneration. */
export function sqliteDeleteGenerationById(db: SqliteDatabase, generationId: string): boolean {
  requireNonEmptyString(generationId, 'generationId');
  return sqliteDeleteGeneration(db, generationId);
}

/** [SQLITE] Mirror of GenerationLifecycleManager.cleanupOldGenerations. */
export function sqliteCleanupOldGenerations(
  db: SqliteDatabase,
  { retainCount = 1 }: { retainCount?: number } = {},
): { deleted: string[]; retainedCount: number } {
  if (!Number.isInteger(retainCount) || retainCount < 0 || retainCount > 10) {
    throw new RangeError('retainCount must be an integer between 0 and 10.');
  }
  const pointer = sqliteGetActivePointer(db);
  const activeId = pointer?.generationId || null;
  const manifests = sqliteListGenerations(db);
  const deleting = manifests.filter((manifest) => manifest.state === 'deleting' && manifest.generationId !== activeId);
  const retained = manifests
    .filter((manifest) => ['retained', 'ready'].includes(manifest.state) && manifest.generationId !== activeId)
    .sort((left, right) =>
      String(right.retainedAt || right.activatedAt || right.createdAt || '').localeCompare(
        String(left.retainedAt || left.activatedAt || left.createdAt || '')
      )
    );
  const toDelete = [...deleting, ...retained.slice(retainCount)];
  const deleted: string[] = [];
  for (const manifest of toDelete) {
    sqliteSetMetadataValue(db, `${GENERATION_CLEANUP_PREFIX}${manifest.generationId}`, {
      generationId: manifest.generationId,
      state: 'cleanup',
      startedAt: new Date().toISOString(),
    });
    if (sqliteDeleteGeneration(db, manifest.generationId)) {
      deleted.push(manifest.generationId);
    }
  }
  return { deleted, retainedCount: Math.min(retainCount, retained.length) };
}

/** [SQLITE] Exported cutover config reader (mirrors getGenerationCutoverConfig). */
export function sqliteReadCutoverConfig(db: SqliteDatabase): SqliteCutoverConfig {
  return sqliteGetCutoverConfig(db);
}

/** [SQLITE] Exported active-pointer reader (mirrors GenerationLifecycleManager.getPointer). */
export function sqliteReadActivePointer(db: SqliteDatabase): ActiveGenerationPointer | null {
  const pointer = sqliteGetActivePointer(db);
  if (!pointer?.generationId) return null;
  return {
    key: GENERATION_ACTIVE_POINTER_KEY,
    generationId: pointer.generationId,
    revision: pointer.revision,
    updatedAt: pointer.updatedAt || new Date().toISOString(),
  };
}

/** [SQLITE] Deletes every row in the SQLite knowledge store (deleteKnowledgeDatabase path). */
export function sqlitePurgeAllData(db: SqliteDatabase) {
  disposePretrainedHnswIndexCache();
  sqliteTransaction(db, () => {
    for (const tableName of [
      'knowledge_records',
      'knowledge_token_lookup',
      'knowledge_alias_lookup',
      'knowledge_vector_lookup',
      'knowledge_pretrained_vector_lookup',
      'knowledge_versions',
      'knowledge_reviews',
      'knowledge_generations',
      'metadata',
      'restore_staging',
    ]) {
      db.exec(`DELETE FROM ${tableName}`);
    }
    if (sqliteTableExists(db, 'knowledge_fts')) {
      db.exec('DELETE FROM knowledge_fts');
    }
  });

}

// ============================ [SQLITE] Restore staging & building-generation lifecycle ============================

/** [SQLITE] Mirror of GenerationLifecycleManager manifest lookup by id. */
export function sqliteGetGenerationManifest(
  db: SqliteDatabase,
  generationId: string,
): GenerationManifest | null {
  requireNonEmptyString(generationId, 'generationId');
  return sqliteGetManifest(db, generationId);
}

/** [SQLITE] Throws when the legacy write barrier is active (commit-time guard). */
export function sqliteAssertWriteBarrierClear(db: SqliteDatabase) {
  const barrier = sqliteGetMetadataValue(db, LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  if (isWriteBarrierActive(barrier)) {
    throw new Error('Knowledge writes are paused for a generation migration.');
  }
}

/** [SQLITE] Mirror of GenerationLifecycleManager.createGeneration (state 'building'). */
export function sqliteCreateBuildingGeneration(
  db: SqliteDatabase,
  {
    generationId,
    parentGenerationId = null,
    reason = 'migration',
    createdAt = new Date().toISOString(),
  }: {
    generationId: string;
    parentGenerationId?: string | null;
    reason?: string;
    createdAt?: string;
  },
): GenerationManifest {
  requireNonEmptyString(generationId, 'generationId');
  requireNonEmptyString(reason, 'reason');
  if (parentGenerationId !== null) requireNonEmptyString(parentGenerationId, 'parentGenerationId');
  if (!Number.isFinite(Date.parse(createdAt))) {
    throw new TypeError('createdAt must be a valid date string.');
  }
  const manifest: GenerationManifest = {
    generationId,
    parentGenerationId,
    state: 'building',
    reason,
    schemaVersion: SQLITE_SCHEMA_VERSION,
    createdAt,
    updatedAt: createdAt,
    recordCount: 0,
    versionCount: 0,
    reviewCount: 0,
    sourceCounts: {},
    liveMutated: false,
  };
  sqliteTransaction(db, () => {
    if (sqliteGetManifest(db, generationId)) {
      throw new Error(`Generation "${generationId}" already exists.`);
    }
    sqlitePutManifest(db, manifest);
  });
  return manifest;
}

/**
 * [SQLITE] Mirror of GenerationKnowledgeRepository.putRecords for a building
 * (non-active) generation. conflictPolicy 'skip' inserts only absent records;
 * 'replace' upserts and rebuilds postings/FTS. Writes abort once the manifest
 * leaves state 'building'.
 */
export async function sqlitePutRecordsToGeneration(
  db: SqliteDatabase,
  generationId: string,
  records: unknown,
  {
    source: fallbackSource = 'pack',
    batchSize = 250,
    conflictPolicy = 'skip',
    respectVerified = true,
    onProgress,
    prenormalized = false,
  }: PutRecordsOptions = {},
): Promise<{ written: number; skipped: number; batches: number }> {
  if (!Array.isArray(records)) {
    throw new TypeError('records must be an array.');
  }
  const inputRecords = records as KnowledgeRecordInput[];
  validateSqlitePutRecordsOptions(batchSize, conflictPolicy, onProgress);
  requireNonEmptyString(generationId, 'generationId');

  const seen = new Set<string>();
  const prepared: GenerationKnowledgeRecord[] = inputRecords.map((record) => {
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new TypeError('Every generation record must be an object.');
    }
    const source = requireNonEmptyString(record.source || fallbackSource || 'pack', 'record.source');
    const normalized = prenormalized
      ? (record.generationId === generationId && record.source === source
        ? record
        : { ...record, generationId, source }) as GenerationKnowledgeRecord
      : normalizeGenerationRecord(record, source, record.id);
    const recordId = requireNonEmptyString(normalized.id, 'record.id');
    const identity = JSON.stringify([source, recordId]);
    if (seen.has(identity)) {
      throw new Error(`Duplicate record identity in generation batch: ${source}/${recordId}.`);
    }
    seen.add(identity);
    return { ...normalized, generationId };
  });

  if (!prepared.length) {
    return { written: 0, skipped: 0, batches: 0 };
  }
  const useBulkOptimizations = prepared.length >= SQLITE_BULK_LOAD_THRESHOLD;

  const runIngest = async (): Promise<{ written: number; skipped: number; batches: number }> => {
    const generationInitiallyEmpty = sqliteCountWhere(db, 'knowledge_records', generationId) === 0;
    const deferSecondaryIndexes = useBulkOptimizations;
    if (deferSecondaryIndexes) {
      sqliteDropSecondaryIndexes(db);
    }

    const pretrainedMetadata = sqliteGetPretrainedEmbeddingMetadata(db);
    let writer: SqliteRecordWriter | null = null;
    let recordExists: SqliteStatement | null = null;
    let written = 0;
    let skipped = 0;
    let batches = 0;

    try {
      writer = createSqliteRecordWriter(db, generationId, {
        skipLookupDeletes: generationInitiallyEmpty,
      });
      const activeWriter = writer;
      recordExists = generationInitiallyEmpty
        ? null
        : db.prepare(
          'SELECT 1 AS found FROM knowledge_records WHERE generationId = ? AND source = ? AND id = ? LIMIT 1'
        );
      for (let offset = 0; offset < prepared.length; offset += batchSize) {
        const batch = prepared.slice(offset, offset + batchSize);
        if (pretrainedMetadata?.ready) {
          const needsEmbedding = batch.filter((record) => !record.pretrainedEmbedding);
          if (needsEmbedding.length) {
            await attachCachedPretrainedEmbeddingsInBatches(
              needsEmbedding,
              () => Promise.resolve(pretrainedMetadata),
              getRecordEmbeddingInput,
              16,
            );
          }
        }

        sqliteTransaction(db, () => {
          guardGenerationWritableSqlite(db, { generationId });
          for (const canonical of batch) {
            const effectivePolicy = respectVerified
              ? resolveRecordConflictPolicy(canonical, conflictPolicy)
              : conflictPolicy;
            if (effectivePolicy === 'skip' && recordExists) {
              recordExists.bind([generationId, canonical.source, canonical.id]);
              const exists = recordExists.step();
              recordExists.reset();
              if (exists) {
                skipped += 1;
                continue;
              }
            }
            activeWriter.upsert(canonical);
            written += 1;
          }
        });
        batches += 1;
        if (typeof onProgress === 'function') {
          await onProgress({
            written,
            skipped,
            total: prepared.length,
            batchesCompleted: batches,
            nextOffset: offset + batch.length,
          });
        }
      }
    } finally {
      writer?.finalize();
      recordExists?.finalize();
      if (deferSecondaryIndexes) {
        sqliteCreateSecondaryIndexes(db);
      }
    }

    return { written, skipped, batches };
  };

  return useBulkOptimizations ? withHighSpeedBulkPragmas(db, runIngest) : runIngest();
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.putVersions for a building generation. */
export function sqlitePutVersionsToGeneration(
  db: SqliteDatabase,
  generationId: string,
  versions: unknown,
  { ignoreConflicts = false }: { ignoreConflicts?: boolean } = {},
): { written: number; skipped: number } {
  if (!Array.isArray(versions)) throw new TypeError('versions must be an array.');
  requireNonEmptyString(generationId, 'generationId');
  const prepared = (versions as KnowledgeRecordInput[]).map((version) => {
    if (!version || typeof version !== 'object' || Array.isArray(version)) {
      throw new TypeError('Every generation version must be an object.');
    }
    const input = version;
    const source = requireNonEmptyString(input.source, 'version.source');
    const recordId = requireNonEmptyString(input.recordId, 'version.recordId');
    const versionId = requireNonEmptyString(input.versionId, 'version.versionId');
    return { ...input, generationId, source, recordId, versionId };
  });
  const seen = new Set<string>();
  for (const version of prepared) {
    const key = JSON.stringify([version.source, version.recordId, version.versionId]);
    if (seen.has(key)) throw new Error('Duplicate version identity in generation batch.');
    seen.add(key);
  }
  if (!prepared.length) return { written: 0, skipped: 0 };
  let written = 0;
  let skipped = 0;
  sqliteTransaction(db, () => {
    guardGenerationWritableSqlite(db, { generationId });
    const writer = createSqliteRecordWriter(db, generationId);
    try {
      for (const version of prepared) {
        const existing = sqliteQueryRow(
          db,
          `SELECT version FROM knowledge_versions
           WHERE generationId = ? AND source = ? AND recordId = ? AND versionId = ? LIMIT 1`,
          [generationId, version.source, version.recordId, version.versionId],
        );
        if (existing) {
          const parsed = sqliteDeserializeJson(existing.version, generationId);
          if (!ignoreConflicts &&
            JSON.stringify(canonicalizeValue(parsed)) !== JSON.stringify(canonicalizeValue(version))) {
            throw new Error('Conflicting version entry.');
          }
          skipped += 1;
          continue;
        }
        writer.putVersion(version as GenerationVersionRecord);
        written += 1;
      }
    } finally {
      writer.finalize();
    }
  });
  return { written, skipped };
}

/** [SQLITE] Mirror of GenerationKnowledgeRepository.putReviewProposals for a building generation. */
export function sqlitePutReviewProposalsToGeneration(
  db: SqliteDatabase,
  generationId: string,
  proposals: unknown,
  { ignoreConflicts = false }: { ignoreConflicts?: boolean } = {},
): { written: number; skipped: number } {
  if (!Array.isArray(proposals)) throw new TypeError('proposals must be an array.');
  requireNonEmptyString(generationId, 'generationId');
  const prepared = (proposals as KnowledgeRecordInput[]).map((proposal) => {
    if (!proposal || typeof proposal !== 'object' || Array.isArray(proposal)) {
      throw new TypeError('Every generation review proposal must be an object.');
    }
    const input = proposal;
    return {
      ...input,
      generationId,
      proposalId: requireNonEmptyString(input.proposalId, 'proposal.proposalId'),
      status: requireNonEmptyString(input.status, 'proposal.status'),
    };
  });
  const seen = new Set<string>();
  for (const proposal of prepared) {
    if (seen.has(proposal.proposalId)) {
      throw new Error('Duplicate proposal identity in generation batch.');
    }
    seen.add(proposal.proposalId);
  }
  if (!prepared.length) return { written: 0, skipped: 0 };
  let written = 0;
  let skipped = 0;
  sqliteTransaction(db, () => {
    guardGenerationWritableSqlite(db, { generationId });
    const writer = createSqliteRecordWriter(db, generationId);
    try {
      for (const proposal of prepared) {
        const existing = sqliteQueryRow(
          db,
          'SELECT proposal FROM knowledge_reviews WHERE generationId = ? AND proposalId = ? LIMIT 1',
          [generationId, proposal.proposalId],
        );
        if (existing) {
          const parsed = sqliteDeserializeJson(existing.proposal, generationId);
          if (!ignoreConflicts &&
            JSON.stringify(canonicalizeValue(parsed)) !== JSON.stringify(canonicalizeValue(proposal))) {
            throw new Error('Conflicting review proposal.');
          }
          skipped += 1;
          continue;
        }
        writer.putReview(proposal as GenerationReviewProposal);
        written += 1;
      }
    } finally {
      writer.finalize();
    }
  });
  return { written, skipped };
}

const SQLITE_CHECKSUM_PAGE_SIZE = 500;
const SQLITE_CHECKSUM_ERROR =
  'Trình duyệt không hỗ trợ Web Crypto API để xác minh checksum SHA-256.';

/**
 * [SQLITE] Deterministic SHA-256 checksum over a generation snapshot. Pages
 * records, versions, and review proposals in fixed keyset order and folds each
 * page digest into a running chain, so memory stays bounded for large
 * generations. Not bit-compatible with the retired checksum format; it only
 * needs to be stable within the SQLite store.
 */
export async function sqliteCalculateGenerationChecksum(
  db: SqliteDatabase,
  generationId: string,
): Promise<string> {
  requireNonEmptyString(generationId, 'generationId');
  let chain = '0'.repeat(64);
  const absorb = async (tag: string, rows: Array<Record<string, unknown>>) => {
    if (!rows.length) return;
    const digest = await sha256Hex(
      JSON.stringify({ tag, generationId, rows }),
      SQLITE_CHECKSUM_ERROR,
    );
    chain = await sha256Hex(`${chain}:${digest}`, SQLITE_CHECKSUM_ERROR);
  };

  let recordSource = '';
  let recordId = '';
  while (true) {
    const rows = sqliteQueryRows(
      db,
      `SELECT source, id, record FROM knowledge_records
       WHERE generationId = ? AND (source > ? OR (source = ? AND id > ?))
       ORDER BY source, id LIMIT ?`,
      [generationId, recordSource, recordSource, recordId, SQLITE_CHECKSUM_PAGE_SIZE],
    );
    if (!rows.length) break;
    await absorb('records', rows);
    const last = rows[rows.length - 1];
    recordSource = String(last.source);
    recordId = String(last.id);
    if (rows.length < SQLITE_CHECKSUM_PAGE_SIZE) break;
  }

  let versionSource = '';
  let versionRecordId = '';
  let versionId = '';
  while (true) {
    const rows = sqliteQueryRows(
      db,
      `SELECT source, recordId, versionId, version FROM knowledge_versions
       WHERE generationId = ? AND (
         source > ? OR (source = ? AND recordId > ?) OR
         (source = ? AND recordId = ? AND versionId > ?)
       )
       ORDER BY source, recordId, versionId LIMIT ?`,
      [
        generationId,
        versionSource,
        versionSource, versionRecordId,
        versionSource, versionRecordId, versionId,
        SQLITE_CHECKSUM_PAGE_SIZE,
      ],
    );
    if (!rows.length) break;
    await absorb('versions', rows);
    const last = rows[rows.length - 1];
    versionSource = String(last.source);
    versionRecordId = String(last.recordId);
    versionId = String(last.versionId);
    if (rows.length < SQLITE_CHECKSUM_PAGE_SIZE) break;
  }

  let proposalId = '';
  while (true) {
    const rows = sqliteQueryRows(
      db,
      `SELECT proposalId, proposal FROM knowledge_reviews
       WHERE generationId = ? AND proposalId > ?
       ORDER BY proposalId LIMIT ?`,
      [generationId, proposalId, SQLITE_CHECKSUM_PAGE_SIZE],
    );
    if (!rows.length) break;
    await absorb('reviews', rows);
    proposalId = String(rows[rows.length - 1].proposalId);
    if (rows.length < SQLITE_CHECKSUM_PAGE_SIZE) break;
  }

  return chain;
}

/**
 * [SQLITE] Mirror of GenerationLifecycleManager.markGenerationReady. Freezes
 * the manifest into 'validating', hashes the frozen snapshot, verifies exact
 * counts/source totals, then marks the generation 'ready'.
 */
export async function sqliteMarkGenerationReady(
  db: SqliteDatabase,
  generationId: string,
  {
    expectedRecordCount,
    expectedVersionCount,
    expectedReviewCount,
    sourceCounts = {},
    checksum,
    validatedAt = new Date().toISOString(),
    beforeChecksumBatch,
  }: {
    expectedRecordCount: number;
    expectedVersionCount: number;
    expectedReviewCount: number;
    sourceCounts?: Record<string, number>;
    checksum?: string;
    validatedAt?: string;
    beforeChecksumBatch?: () => void | Promise<void>;
  },
): Promise<GenerationManifest> {
  requireNonEmptyString(generationId, 'generationId');
  for (const [name, value] of Object.entries({
    expectedRecordCount, expectedVersionCount, expectedReviewCount,
  })) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative integer.`);
    }
  }
  if (checksum !== undefined && (typeof checksum !== 'string' || !/^[a-f0-9]{64}$/i.test(checksum))) {
    throw new TypeError('checksum must be a SHA-256 hex digest when provided.');
  }
  const validatedAtValue = validatedAt ?? new Date().toISOString();
  if (!Number.isFinite(Date.parse(validatedAtValue))) {
    throw new TypeError('validatedAt must be a valid date string.');
  }

  sqliteTransaction(db, () => {
    const manifest = sqliteGetManifest(db, generationId);
    if (!manifest || !['building', 'validating'].includes(manifest.state)) {
      throw new Error('Generation cannot enter validation from its current state.');
    }
    if (manifest.state === 'building') {
      sqlitePutManifest(db, { ...manifest, state: 'validating', updatedAt: validatedAtValue });
    }
  });

  const actualChecksum = await sqliteCalculateGenerationChecksum(db, generationId);
  await beforeChecksumBatch?.();
  if (checksum !== undefined && checksum.toLowerCase() !== actualChecksum) {
    throw new Error('Generation checksum mismatch; the frozen snapshot was not marked ready.');
  }

  return sqliteTransaction(db, () => {
    const manifest = sqliteGetManifest(db, generationId);
    if (!manifest || manifest.state !== 'validating') {
      throw new Error('Generation validation failed; counts or source totals did not match.');
    }
    const counts = sqliteGenerationCounts(db, generationId);
    const sourceCountsMatch = Object.entries(sourceCounts).every(
      ([source, count]) => counts.sourceCounts[source] === count,
    );
    if (counts.recordCount !== expectedRecordCount ||
      counts.versionCount !== expectedVersionCount ||
      counts.reviewCount !== expectedReviewCount ||
      !sourceCountsMatch) {
      throw new Error('Generation validation failed; counts or source totals did not match.');
    }
    const ready: GenerationManifest = {
      ...manifest,
      state: 'ready',
      recordCount: counts.recordCount,
      versionCount: counts.versionCount,
      reviewCount: counts.reviewCount,
      sourceCounts: counts.sourceCounts,
      checksum: actualChecksum,
      validatedAt: validatedAtValue,
      updatedAt: validatedAtValue,
    };
    sqlitePutManifest(db, ready);
    return ready;
  });
}

/** [SQLITE] Mirror of GenerationLifecycleManager.activateGeneration (ready → active + broadcast). */
export function sqliteActivateGeneration(
  db: SqliteDatabase,
  generationId: string,
  {
    activatedAt = new Date().toISOString(),
    cutover = null,
    extraMetadataPuts = [],
    deleteMetadataKeys = [],
    checkWriteBarrier = false,
  }: {
    activatedAt?: string;
    cutover?: { reason?: string } | null;
    extraMetadataPuts?: MetadataPut[];
    deleteMetadataKeys?: string[];
    checkWriteBarrier?: boolean;
  } = {},
): ActiveGenerationPointer {
  const switched = switchActiveGenerationSqlite(db, generationId, {
    timestamp: activatedAt,
    requiredState: 'ready',
    cutover,
    extraMetadataPuts,
    deleteMetadataKeys,
    checkWriteBarrier,
    abortMessage: 'Generation activation was aborted.',
  });
  sqliteEmitGenerationMessages(switched.pointer, switched.cutover, false);
  return switched.pointer;
}

// ---- [SQLITE] Staged restore (restore_staging table replaces the IDB staging store) ----

/** [SQLITE] Inserts one batch of staged backup entries; duplicate keys abort the batch. */
export function sqliteStageRestoreBatch(
  db: SqliteDatabase,
  restoreId: string,
  entries: KnowledgeRecordInput[],
) {
  requireNonEmptyString(restoreId, 'restoreId');
  if (!Array.isArray(entries) || !entries.length) return;
  sqliteTransaction(db, () => {
    const insert = db.prepare(
      'INSERT INTO restore_staging(restoreId, source, id, record) VALUES (?, ?, ?, ?)'
    );
    try {
      for (const entry of entries) {
        const record = entry as Record<string, unknown>;
        const source = requireNonEmptyString(record.source, 'staged.source');
        const id = requireNonEmptyString(record.id, 'staged.id');
        let rowError: unknown = null;
        try {
          insert.bind([restoreId, source, id, JSON.stringify(record)]);
          insert.step();
        } catch (error) {
          rowError = error;
        }
        try {
          insert.reset();
        } catch (error) {
          rowError ??= error;
        }
        if (rowError) {
          const message = rowError instanceof Error ? rowError.message : String(rowError);
          if (/constraint|unique/i.test(message)) {
            throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.', { cause: rowError });
          }
          throw rowError;
        }
      }
    } finally {
      insert.finalize();
    }
  });
}

/** [SQLITE] Counts staged rows for one restore session. */
export function sqliteCountStagedRestore(db: SqliteDatabase, restoreId: string): number {
  requireNonEmptyString(restoreId, 'restoreId');
  const row = sqliteQueryRow(
    db,
    'SELECT COUNT(*) AS total FROM restore_staging WHERE restoreId = ?',
    [restoreId],
  );
  return Number(row?.total ?? 0);
}

export interface SqliteStagedRestoreRow {
  source: string;
  id: string;
  record: Record<string, unknown>;
}

/** [SQLITE] Keyset page over staged rows ordered by (source, id) — mirrors the IDB [restoreId, source, id] key order. */
export function sqliteReadStagedRestorePage(
  db: SqliteDatabase,
  restoreId: string,
  after: { source: string; id: string } | null,
  limit = 500,
): SqliteStagedRestoreRow[] {
  requireNonEmptyString(restoreId, 'restoreId');
  if (!Number.isInteger(limit) || limit < 1 || limit > 2000) {
    throw new RangeError('limit must be between 1 and 2000.');
  }
  const rows = after === null
    ? sqliteQueryRows(
      db,
      `SELECT source, id, record FROM restore_staging
       WHERE restoreId = ? ORDER BY source, id LIMIT ?`,
      [restoreId, limit],
    )
    : sqliteQueryRows(
      db,
      `SELECT source, id, record FROM restore_staging
       WHERE restoreId = ? AND (source > ? OR (source = ? AND id > ?))
       ORDER BY source, id LIMIT ?`,
      [restoreId, after.source, after.source, after.id, limit],
    );
  const result: SqliteStagedRestoreRow[] = [];
  for (const row of rows) {
    let record: unknown = null;
    try {
      record = JSON.parse(String(row.record)) as unknown;
    } catch {
      record = null;
    }
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new Error('Staging chứa bản ghi không hợp lệ.');
    }
    result.push({
      source: String(row.source),
      id: String(row.id),
      record: record as Record<string, unknown>,
    });
  }
  return result;
}

/** [SQLITE] Deletes all staged rows for one restore session; returns the removed count. */
export function sqliteDeleteStagedRestoreRows(db: SqliteDatabase, restoreId: string): number {
  requireNonEmptyString(restoreId, 'restoreId');
  return sqliteTransaction(db, () => {
    const countRow = sqliteQueryRow(
      db,
      'SELECT COUNT(*) AS total FROM restore_staging WHERE restoreId = ?',
      [restoreId],
    );
    const deleted = Number(countRow?.total ?? 0);
    if (deleted > 0) {
      const statement = db.prepare('DELETE FROM restore_staging WHERE restoreId = ?');
      try {
        statement.bind([restoreId]);
        statement.step();
      } finally {
        statement.reset();
        statement.finalize();
      }
    }
    return deleted;
  });
}

export interface SqliteMetadataEntry {
  key: string;
  value: unknown;
}

/** [SQLITE] Lists every metadata key/value pair (restore-journal and cleanup scans). */
export function sqliteListMetadataEntries(db: SqliteDatabase): SqliteMetadataEntry[] {
  const rows = sqliteQueryRows(db, 'SELECT key, value FROM metadata', []);
  const entries: SqliteMetadataEntry[] = [];
  for (const row of rows) {
    let value: unknown = row.value;
    if (typeof value === 'string') {
      try {
        value = JSON.parse(value) as unknown;
      } catch {
        // keep raw string
      }
    }
    entries.push({ key: String(row.key), value });
  }
  return entries;
}

// ---------------------------------------------------------------------------
// [SQLITE-REMOTE] Browser main-thread transport.
//
// OPFS sync access handles (createSyncAccessHandle) only exist inside Dedicated
// Web Workers, so the SQLite store can only live in a worker on the web. On the
// browser main thread every storage call is proxied over postMessage to the
// dedicated knowledge worker hosted by knowledgeSearch.worker.ts. Node.js and
// DOM-less test environments keep the in-process :memory: database.
// ---------------------------------------------------------------------------

export function isDedicatedWorkerScope(): boolean {
  const ctor = (globalThis as { DedicatedWorkerGlobalScope?: new () => object })
    .DedicatedWorkerGlobalScope;
  return typeof ctor === 'function' && globalThis instanceof ctor;
}

export function isBrowserMainThread(): boolean {
  return !isDedicatedWorkerScope() &&
    typeof window !== 'undefined' &&
    typeof window.Worker === 'function';
}

/**
 * True when storage calls must be proxied to the dedicated SQLite worker.
 * Workers (search/install workers) and Node tests always run the store
 * in-process; only the browser main thread goes remote.
 */
export function isRemoteKnowledgeStore(): boolean {
  return isBrowserMainThread();
}

export interface KnowledgeRemoteRequest {
  /** Module namespace to dispatch on the worker: 'knowledgeDatabase' | 'knowledgeBackup'. */
  module?: string;
  /** When true the worker injects its own SqliteDatabase as first argument. */
  store?: boolean;
  fn: string;
  args: unknown[];
}

export interface KnowledgeRemoteTransport {
  call(request: KnowledgeRemoteRequest): Promise<unknown>;
  openStream(request: KnowledgeRemoteRequest): ReadableStream;
}

let knowledgeRemoteTransport: KnowledgeRemoteTransport | null = null;

export function registerKnowledgeRemoteTransport(transport: KnowledgeRemoteTransport | null) {
  knowledgeRemoteTransport = transport;
}

function requireRemoteTransport(): KnowledgeRemoteTransport {
  if (!knowledgeRemoteTransport) {
    throw new Error(
      'Kho kiến thức từ xa chưa được khởi tạo. Hãy tải workerClients trước khi dùng kho kiến thức.'
    );
  }
  return knowledgeRemoteTransport;
}

/**
 * Invokes an exported storage function on the dedicated worker.
 * Typed as Promise<never> so it can be returned from any async signature.
 */
export function remoteKnowledgeInvoke(
  fn: string,
  args: unknown[] = [],
  module = 'knowledgeDatabase',
): Promise<never> {
  if (!isRemoteKnowledgeStore()) {
    return Promise.reject(new Error('remoteKnowledgeInvoke chỉ dùng trên main thread trình duyệt.'));
  }
  return requireRemoteTransport().call({ module, fn, args }) as Promise<never>;
}

/** Invokes a generationIndexing store function; the worker injects its db handle. */
export function remoteKnowledgeStoreInvoke(fn: string, args: unknown[] = []): Promise<never> {
  if (!isRemoteKnowledgeStore()) {
    return Promise.reject(new Error('remoteKnowledgeStoreInvoke chỉ dùng trên main thread trình duyệt.'));
  }
  return requireRemoteTransport().call({ store: true, fn, args }) as Promise<never>;
}

/** Opens a pull-based ReadableStream backed by a worker-side stream. */
export function remoteKnowledgeOpenStream(
  fn: string,
  args: unknown[] = [],
  module = 'knowledgeBackup',
): ReadableStream {
  if (!isRemoteKnowledgeStore()) {
    throw new Error('remoteKnowledgeOpenStream chỉ dùng trên main thread trình duyệt.');
  }
  return requireRemoteTransport().openStream({ module, fn, args });
}

// ---------------------------------------------------------------------------
// RPC argument (de)serialization: function values cannot cross postMessage,
// so callbacks are extracted and re-injected on the worker side.
// ---------------------------------------------------------------------------

const RPC_CALLBACK_TAG = '__demiRpcCallback__';

interface RpcCallbackMarker {
  [RPC_CALLBACK_TAG]: number;
}

function isPlainRpcObject(value: unknown): value is Record<string, unknown> {
  if (value === null || typeof value !== 'object') return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * Deep-copies args for postMessage: functions become {__demiRpcCallback__: n}
 * markers and are returned separately in traversal order.
 */
export function serializeRpcArgs(args: unknown[]): { payload: unknown[]; callbacks: unknown[] } {
  const callbacks: unknown[] = [];
  const seen = new WeakSet<object>();
  const walk = (value: unknown, depth: number): unknown => {
    if (typeof value === 'function') {
      const index = callbacks.length;
      callbacks.push(value);
      return { [RPC_CALLBACK_TAG]: index } satisfies RpcCallbackMarker;
    }
    if (value === null || typeof value !== 'object') return value;
    if (value instanceof ArrayBuffer || ArrayBuffer.isView(value)) return value;
    if (depth > 24) throw new TypeError('Tham số RPC vượt quá độ sâu cho phép.');
    if (seen.has(value)) throw new TypeError('Tham số RPC chứa tham chiếu vòng.');
    seen.add(value);
    if (Array.isArray(value)) {
      return value.map((item) => walk(item, depth + 1));
    }
    if (!isPlainRpcObject(value)) return value;
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value)) {
      out[key] = walk((value as Record<string, unknown>)[key], depth + 1);
    }
    return out;
  };
  return { payload: args.map((arg) => walk(arg, 0)), callbacks };
}

/** Rebuilds args on the worker: markers become progress-forwarding callbacks. */
export function deserializeRpcArgs(
  payload: unknown[],
  makeCallback: (index: number) => (...callbackArgs: unknown[]) => void,
): unknown[] {
  const walk = (value: unknown, depth: number): unknown => {
    if (value === null || typeof value !== 'object') return value;
    if (Array.isArray(value)) {
      if (depth > 24) return value;
      return value.map((item) => walk(item, depth + 1));
    }
    if (!isPlainRpcObject(value)) return value;
    const marker = (value as Record<string, unknown>)[RPC_CALLBACK_TAG];
    if (typeof marker === 'number' && Object.keys(value).length === 1) {
      return makeCallback(marker);
    }
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value)) {
      out[key] = walk((value as Record<string, unknown>)[key], depth + 1);
    }
    return out;
  };
  return payload.map((arg) => walk(arg, 0));
}

// ---------------------------------------------------------------------------
// [SQLITE-TESTHOOK] Statement-failure injection used by browser storage tests.
// The DB lives in a worker, so tests cannot monkeypatch db.prepare directly;
// they arm/disarm this hook over the store RPC channel instead.
// ---------------------------------------------------------------------------

interface SqliteFailurePatch {
  originalPrepare: SqliteDatabase['prepare'] | null;
  pattern: RegExp | null;
  remaining: number;
  message: string;
}

const sqliteFailurePatch: SqliteFailurePatch = {
  originalPrepare: null,
  pattern: null,
  remaining: 0,
  message: '',
};

/** Arms a one-shot/per-pattern prepare() failure injector on the open DB. */
export function sqliteArmStatementFailure(
  db: SqliteDatabase,
  { pattern, times = 1, message = 'Injected statement failure.' }: {
    pattern: string;
    times?: number;
    message?: string;
  },
): boolean {
  if (sqliteFailurePatch.originalPrepare) return false;
  const regex = new RegExp(pattern, 'i');
  const original = db.prepare.bind(db);
  sqliteFailurePatch.originalPrepare = original;
  sqliteFailurePatch.pattern = regex;
  sqliteFailurePatch.remaining = Math.max(1, Math.floor(times));
  sqliteFailurePatch.message = message;
  db.prepare = (sql: string) => {
    if (sqliteFailurePatch.pattern && sqliteFailurePatch.remaining > 0 &&
      regex.test(sql)) {
      sqliteFailurePatch.remaining -= 1;
      throw new Error(sqliteFailurePatch.message);
    }
    return original(sql);
  };
  return true;
}

/** Restores the original prepare() implementation. */
export function sqliteDisarmStatementFailure(db: SqliteDatabase): boolean {
  if (!sqliteFailurePatch.originalPrepare) return false;
  db.prepare = sqliteFailurePatch.originalPrepare;
  sqliteFailurePatch.originalPrepare = null;
  sqliteFailurePatch.pattern = null;
  sqliteFailurePatch.remaining = 0;
  sqliteFailurePatch.message = '';
  return true;
}


// === Section 2: Knowledge Database Repository Facade ===
const KNOWLEDGE_BATCH_SIZE = 250;
const MAX_SEARCH_CANDIDATES_PER_TERM = 120;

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
type KnowledgeProgressCallback = (progress: KnowledgeProgress) => void | Promise<void>;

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
 * SAH pool; restricted/iframe contexts, incognito tabs, and Node tests fall back
 * to :memory: on the WASM linear memory. Throws when sqlite-wasm cannot initialize at all.
 */
function resolveSqliteKnowledgeDb(): Promise<SqliteDatabase> {
  return requireSqliteKnowledgeDb('Kho kiến thức không khả dụng trong môi trường này.');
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
  const db = await resolveSqliteKnowledgeDb();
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
function normalizeUniqueKnowledgeRecords(
  records: unknown[],
  source: string,
  duplicateError: (id: unknown) => string,
  mapRecord?: (record: KnowledgeRecord) => KnowledgeRecord,
): KnowledgeRecord[] {
  const ids = new Set<unknown>();
  return records.map((raw) => {
    const input = mapRecord ? mapRecord(raw as KnowledgeRecord) : (raw as KnowledgeRecord);
    const record = normalizeKnowledgeRecord(input, source);
    if (ids.has(record.id)) {
      throw new Error(duplicateError(record.id));
    }
    ids.add(record.id);
    return record;
  });
}

function validateVectorSearchParams(
  source: string | null,
  limit: number,
  candidateLimit: number,
  minScore: number,
) {
  if (source !== null) assertKnowledgeSource(source);
  if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
    !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
    typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
    throw new RangeError('Tham số Vector Search không hợp lệ.');
  }
}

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
  validateBatchSize(batchSize, { min: 1, max: MAX_KNOWLEDGE_BATCH_SIZE });
  if (!['replace', 'skip'].includes(conflictPolicy)) {
    throw new Error('conflictPolicy phải là "replace" hoặc "skip".');
  }
  if (onProgress !== undefined && typeof onProgress !== 'function') {
    throw new TypeError('onProgress phải là một hàm.');
  }

  // Normalize once up-front so storage validates with consistent Vietnamese
  // error messages and enforces the duplicate-ID guard.
  const normalized = prenormalized
    ? records
    : normalizeUniqueKnowledgeRecords(records, source, (id) => `ID bị trùng trong dữ liệu: ${id}.`);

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

  const normalized = normalizeUniqueKnowledgeRecords(
    records,
    source,
    (id) => `ID bị trùng trong nguồn ${source}: ${id}.`,
  );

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

  const normalized = normalizeUniqueKnowledgeRecords(
    records,
    'pack',
    (id) => `ID bị trùng trong gói kiến thức: ${id}.`,
    (record) => ({ ...record, packId }),
  );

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
  validateVectorSearchParams(source, limit, candidateLimit, minScore);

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
  validateVectorSearchParams(source, limit, candidateLimit, minScore);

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
  onProgress?: KnowledgeProgressCallback;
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
  onProgress?: KnowledgeProgressCallback;
} = {}) {
  const remoteResult = invokeKnowledge('clearPretrainedEmbeddingIndex', [{ batchSize, onProgress }]);
  if (remoteResult) return remoteResult;
  validateBatchSize(batchSize, {
    min: 1,
    max: 1000,
    message: 'Kích thước lô xóa embedding phải từ 1 đến 1000.',
  });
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
  onProgress?: KnowledgeProgressCallback;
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
  sqliteEmitGenerationMessages(switched.pointer, switched.cutover, true);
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
  // Keep the worker-owned OPFS connection open after purging. Closing and
  // reopening the SAH-pool database can leave its sync access handle reserved,
  // causing the next operation to fail with createSyncAccessHandle().
  const sqliteDb = await initSqliteKnowledgeDb();
  if (sqliteDb) sqlitePurgeAllData(sqliteDb);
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

export async function releaseKnowledgeWriteBarrier(token: WriteBarrierToken) {
  const remote = invokeKnowledgeStore('releaseLegacyKnowledgeWriteBarrier', [token]);
  if (remote) return remote;
  const sqliteDb = await resolveSqliteKnowledgeDb();
  return releaseLegacyKnowledgeWriteBarrier(sqliteDb, token);
}


// === Section 3: Backup Streaming, Staging & Restore Management ===
const KNOWLEDGE_BACKUP_FORMAT = 'demi-knowledge-stream';
const KNOWLEDGE_BACKUP_VERSION = 2;
const KNOWLEDGE_BACKUP_CHUNK_SIZE = 1000;
const BACKUP_CRYPTO_ERROR = 'Trình duyệt cần Web Crypto API để kiểm tra checksum backup.';

type BackupProgressInfo = {
  stage?: string;
  processed?: number;
  total?: number;
  chunks?: number;
  records?: number;
  label?: string;
};
type BackupProgressCallback = (progress: BackupProgressInfo) => void;

type KnowledgeBackupSource = (typeof KNOWLEDGE_SOURCES)[number];

interface StreamBackupHeader {
  type: 'header';
  format: string;
  version: number;
  createdAt?: string;
  chunkSize?: number;
  sources: string[];
  includesHistory?: boolean;
}

interface StreamBackupEnd {
  type: 'end';
  chunks: number;
  records: number;
  rootChecksum: string;
}

interface StreamBackupComplete {
  type: 'complete';
  version: number;
  chunks: number;
  records: number;
  rootChecksum: string;
}

interface SnapshotPageInfo {
  records?: unknown[];
  hasMore?: boolean;
  nextCursor?: unknown;
  generationId?: string;
  pointerRevision?: number | null;
}

interface StagedBackupEntry {
  source: string;
  id: string;
  [key: string]: unknown;
}

interface ReadableBackupFile {
  name?: string;
  size?: number;
  stream?: () => ReadableStream<Uint8Array>;
  text?: () => Promise<unknown>;
}

type VerifiedStreamEntry =
  | { type: 'version'; rawRecord: StagedBackupEntry; version: GenerationVersionRecord }
  | { type: 'review'; rawRecord: StagedBackupEntry; proposal: GenerationReviewProposal }
  | { type: 'record'; source: KnowledgeBackupSource; record: StagedBackupEntry }
  | StreamBackupComplete;

type RestoreSources = readonly string[];

interface RestoreStreamOptions {
  batchSize?: number;
  replaceSources?: RestoreSources;
  retainCount?: number;
  reason?: string;
}

interface CommitStagedRestoreOptions {
  replaceSources?: RestoreSources;
  retainCount?: number;
}

interface RestoreJournal {
  restoreId?: string;
  state?: string;
  records?: number;
  startedAt?: string;
  generationId?: string;
  createdAt?: string;
  reason?: string;
  [key: string]: unknown;
}

function requireBackupSqliteDb(): Promise<SqliteDatabase> {
  return requireSqliteKnowledgeDb('Kho kiến thức SQLite không khả dụng trên trình duyệt này.');
}

/**
 * Remote-store dispatch for knowledgeBackup RPCs. Returns a pending promise
 * when the store lives in the dedicated worker, or null when the caller must
 * run the local SQLite path.
 */
function invokeBackup(fn: string, args: unknown[]): Promise<never> | null {
  return isRemoteKnowledgeStore()
    ? remoteKnowledgeInvoke(fn, args, 'knowledgeBackup')
    : null;
}

type StagedRestoreResult = {
  restoreId: string;
  records: number;
  chunks: number;
  rootChecksum?: string;
  state: 'staged';
};

type BundledKnowledgeData = typeof import('../data/demi-knowledge.json');

type BackupRecord = Record<string, unknown> & { source?: unknown };

interface FullBackupData {
  storage: Record<string, unknown>;
  bundledKnowledge: Record<string, unknown> & { qaData: BackupRecord[] };
  knowledgeHistory: { versions: unknown[]; reviews: unknown[] };
  [key: string]: unknown;
}

interface BackupSummary {
  schemaVersion: unknown;
  original: number;
  learned: number;
  unknown: number;
  chat: number;
  versions: number;
  reviews: number;
}

export type PendingBackup =
  | { kind: 'full-backup'; fileName: string; backup: FullBackupData; summary: BackupSummary; signature?: string }
  | { kind: 'streaming-backup'; fileName: string; staged: StagedRestoreResult };

type FullBackupPending = Extract<PendingBackup, { kind: 'full-backup' }>;
type StreamingBackupPending = Extract<PendingBackup, { kind: 'streaming-backup' }>;

export interface BackupNotice {
  type?: string;
  title?: string;
  message?: string;
  warnings?: string[];
  [key: string]: unknown;
}

export type BackupProgressState = (BackupProgressInfo & { active?: boolean }) | null;

interface BackupManagementOptions {
  knowledgeData: unknown;
  setKnowledgeSnapshot(snapshot: { data: BundledKnowledgeData; signature: string }): void;
  setMessages(messages: unknown): void;
  refreshAfterFullRestore(): unknown;
  refreshLearnedKnowledge(): unknown;
  refreshReviewProposals(): unknown;
  clearExportReview(): unknown;
  appendBotReply(text: string): unknown;
  setBackupProgress?(progress: BackupProgressState): void;
  setBackupNotice?(notice: BackupNotice | null): void;
  setPendingBackupConfirm?(pending: PendingBackup | null): void;
  setShowLearningManager?(open: boolean): void;
}

interface SaveFilePickerType {
  description?: string;
  accept: Record<string, readonly string[]>;
}

interface SaveFilePickerOptions {
  suggestedName?: string;
  types?: SaveFilePickerType[];
}

interface SaveFilePickerHandle {
  createWritable: () => Promise<WritableStream>;
}

interface BackupFileLike {
  name: string;
  size: number;
  stream?: () => ReadableStream<Uint8Array>;
  text: () => Promise<unknown>;
}

interface BackupImportEvent {
  currentTarget: {
    files?: ArrayLike<BackupFileLike> | null;
    value: string;
  };
}


function validateStreamBackupHeader(item: Record<string, unknown>): StreamBackupHeader {
  const wasmEngine = getWasmBackupReconcileEngine();
  if (wasmEngine?.validateStreamBackupHeader) {
    wasmEngine.validateStreamBackupHeader(JSON.stringify(item));
    return item as unknown as StreamBackupHeader;
  }
  const version = item.version;
  const sources = item.sources;
  if (item.type !== 'header' || item.format !== KNOWLEDGE_BACKUP_FORMAT ||
    typeof version !== 'number' || ![1, KNOWLEDGE_BACKUP_VERSION].includes(version) ||
    !Array.isArray(sources) ||
    KNOWLEDGE_SOURCES.some((source) => !sources.includes(source))) {
    throw new Error('Định dạng hoặc phiên bản backup không được hỗ trợ.');
  }
  if (version === KNOWLEDGE_BACKUP_VERSION && item.includesHistory !== true) {
    throw new Error('Backup streaming thiếu lịch sử phiên bản và rà soát.');
  }
  return item as unknown as StreamBackupHeader;
}

function line(value: unknown) {
  return new TextEncoder().encode(`${JSON.stringify(value)}\n`);
}

async function* backupLines({
  chunkSize = KNOWLEDGE_BACKUP_CHUNK_SIZE,
  onProgress,
}: {
  chunkSize?: number;
  onProgress?: BackupProgressCallback;
} = {}) {
  if (!Number.isInteger(chunkSize) || chunkSize < 1 || chunkSize > 1000) {
    throw new RangeError('chunkSize phải nằm trong khoảng 1–1.000.');
  }

  const initialCutover = await getGenerationCutoverConfig().catch(() => null);
  const initialActiveId = initialCutover?.activeGenerationId;
  let pinnedGenerationId: string | null = typeof initialActiveId === 'string' ? initialActiveId : null;
  let pinnedPointerRevision: number | null = null;
  const assertSameSnapshot = (page: SnapshotPageInfo) => {
    if (pinnedGenerationId === null && page?.generationId) {
      pinnedGenerationId = page.generationId;
    }
    if (pinnedPointerRevision === null && page?.pointerRevision != null) {
      pinnedPointerRevision = page.pointerRevision;
    }
  };
  const pinOptions = () => (pinnedGenerationId
    ? { expectedGenerationId: pinnedGenerationId, expectedPointerRevision: pinnedPointerRevision }
    : {});

  yield line({
    type: 'header',
    format: KNOWLEDGE_BACKUP_FORMAT,
    version: KNOWLEDGE_BACKUP_VERSION,
    createdAt: new Date().toISOString(),
    chunkSize,
    sources: KNOWLEDGE_SOURCES,
    includesHistory: true,
  });

  let chunkIndex = 0;
  let totalRecords = 0;
  let chain = '0'.repeat(64);
  let batch: unknown[] = [];

  const emitChunk = async function* (records: unknown[]) {
    const payload = JSON.stringify(records);
    const checksum = await sha256Hex(payload, BACKUP_CRYPTO_ERROR);
    chain = await sha256Hex(`${chain}:${chunkIndex}:${checksum}`, BACKUP_CRYPTO_ERROR);
    yield line({ type: 'chunk', index: chunkIndex, count: records.length, checksum, chain, records });
    chunkIndex += 1;
    totalRecords += records.length;
    onProgress?.({ stage: 'export', processed: totalRecords, chunks: chunkIndex });
  };

  const iterateExportEntries = async function* () {
    for (const source of KNOWLEDGE_SOURCES) {
      let afterId = null;
      while (true) {
        const page = await getKnowledgePage({ source, afterId, limit: 200, ...pinOptions() });
        assertSameSnapshot(page);
        for (const record of page.records) yield record;
        if (!page.hasMore) break;
        afterId = page.nextCursor;
      }
    }
    let versionCursor: string[] | null = null;
    while (true) {
      const page = await getKnowledgeVersionPage({ afterKey: versionCursor, limit: 1000, ...pinOptions() });
      assertSameSnapshot(page);
      for (const version of page.records) {
        yield {
          backupType: 'knowledge-version',
          source: 'version',
          id: JSON.stringify([version.source, version.recordId, version.versionId]),
          version,
        };
      }
      if (!page.hasMore) break;
      versionCursor = page.nextCursor;
    }

    let reviewCursor: string | null = null;
    while (true) {
      const page = await getKnowledgeReviewPage({ afterId: reviewCursor, limit: 1000, ...pinOptions() });
      assertSameSnapshot(page);
      for (const proposal of page.records) {
        yield {
          backupType: 'knowledge-review',
          source: 'review',
          id: proposal.proposalId,
          proposal,
        };
      }
      if (!page.hasMore) break;
      reviewCursor = page.nextCursor;
    }
  };

  for await (const entry of iterateExportEntries()) {
    batch.push(entry);
    if (batch.length >= chunkSize) {
      yield* emitChunk(batch);
      batch = [];
    }
  }
  if (batch.length) yield* emitChunk(batch);
  yield line({ type: 'end', chunks: chunkIndex, records: totalRecords, rootChecksum: chain });
}

export function createKnowledgeBackupStream(options: {
  chunkSize?: number;
  onProgress?: BackupProgressCallback;
}) {
  if (isRemoteKnowledgeStore()) {
    // ReadableStream cannot cross postMessage; the transport rebuilds a
    // pull-based stream backed by the worker's export generator.
    return remoteKnowledgeOpenStream('createKnowledgeBackupStream', [options], 'knowledgeBackup');
  }
  const iterator = backupLines(options);
  return new ReadableStream({
    async pull(controller) {
      try {
        const next = await iterator.next();
        if (next.done) controller.close();
        else controller.enqueue(next.value);
      } catch (error) {
        controller.error(error);
      }
    },
    async cancel() {
      await iterator.return?.();
    },
  });
}

/** @returns {Promise<never>} */
async function discardAfterRestoreFailure(restoreId: string, originalError: unknown): Promise<never> {
  try {
    await discardStagedKnowledgeRestore(restoreId);
  } catch (cleanupError) {
    const originalMessage = formatErrorMessage(originalError, String(originalError));
    const cleanupMessage = formatErrorMessage(cleanupError, String(cleanupError));
    throw new Error(
      `Khôi phục thất bại (${originalMessage}) và không thể dọn staging (${cleanupMessage}).`,
      { cause: cleanupError }
    );
  }
  throw originalError;
}

async function putStagedBatch(db: SqliteDatabase, restoreId: string, records: StagedBackupEntry[]) {
  sqliteStageRestoreBatch(db, restoreId, records);
}

async function* readLines(file: ReadableBackupFile) {
  if (file?.stream && typeof file.stream === 'function') {
    const reader = file.stream().getReader();
    const decoder = new TextDecoder();
    let pending = '';
    let finished = false;
    try {
      while (true) {
        const { value, done } = await reader.read();
        pending += decoder.decode(value || new Uint8Array(), { stream: !done });
        let newline;
        while ((newline = pending.indexOf('\n')) >= 0) {
          const current = pending.slice(0, newline);
          pending = pending.slice(newline + 1);
          if (current.trim()) yield current;
        }
        if (done) {
          finished = true;
          break;
        }
      }
      if (pending.trim()) yield pending;
    } finally {
      if (!finished) {
        await reader.cancel?.().catch(() => {});
      }
      reader.releaseLock();
    }
    return;
  }
  if (typeof file?.text === 'function') {
    // Compatibility fallback for environments without File.stream().
    const text = await file.text();
    if (typeof text !== 'string') {
      throw new TypeError('Tệp backup không trả về nội dung văn bản.');
    }
    for (const entry of text.split(/\r?\n/)) if (entry.trim()) yield entry;
    return;
  }
  throw new TypeError('Tệp backup không hỗ trợ đọc dạng stream.');
}

async function* iterateVerifiedStreamRecords(
  file: ReadableBackupFile,
  { allowedSources = KNOWLEDGE_SOURCES }: { allowedSources?: readonly string[] } = {},
): AsyncGenerator<VerifiedStreamEntry> {
  if (file?.size != null && file.size <= 0) {
    throw new Error('Tệp backup streaming rỗng hoặc không có dữ liệu.');
  }

  let header: StreamBackupHeader | null = null;
  let end: StreamBackupEnd | null = null;
  let chunkIndex = 0;
  let totalItems = 0;
  let chain = '0'.repeat(64);
  let sawAnyLine = false;

  for await (const rawLine of readLines(file)) {
    sawAnyLine = true;
    const wasmEngine = getWasmBackupReconcileEngine();
    let item: Record<string, unknown>;
    if (wasmEngine?.parseBackupNdjsonLine) {
      item = JSON.parse(wasmEngine.parseBackupNdjsonLine(rawLine)) as Record<string, unknown>;
    } else {
      try { item = JSON.parse(rawLine) as Record<string, unknown>; }
      catch { throw new Error('Backup chứa dòng JSON không hợp lệ.'); }
    }

    if (!header) {
      header = validateStreamBackupHeader(item);
      continue;
    }

    if (item.type === 'chunk') {
      const chunkIndexValue = item.index;
      const chunkCount = item.count;
      const chunkRecords = item.records;
      if (end || chunkIndexValue !== chunkIndex || !Array.isArray(chunkRecords) ||
        chunkCount !== chunkRecords.length || chunkRecords.length < 1 ||
        chunkRecords.length > 1000) {
        throw new Error('Cấu trúc chunk backup không hợp lệ.');
      }
      const records = chunkRecords as unknown[];
      const payload = JSON.stringify(records);
      if (wasmEngine?.verifyBackupChunkLine) {
        const verifiedChunk = JSON.parse(
          wasmEngine.verifyBackupChunkLine(
            rawLine,
            payload,
            chunkIndex,
            chain,
            header.version,
            JSON.stringify(allowedSources),
          ),
        ) as { nextChain: string };
        chain = verifiedChunk.nextChain;
      } else {
        const checksum = await sha256Hex(payload, BACKUP_CRYPTO_ERROR);
        if (checksum !== item.checksum) throw new Error(`Checksum chunk ${chunkIndex} không khớp.`);
        chain = await sha256Hex(`${chain}:${chunkIndex}:${checksum}`, BACKUP_CRYPTO_ERROR);
        if (chain !== item.chain) throw new Error(`Chuỗi checksum chunk ${chunkIndex} không khớp.`);
      }

      for (const rawValue of records) {
        totalItems += 1;
        const rawRecord = asUnknownRecord(rawValue);
        if (!rawRecord) throw new Error('Backup chứa bản ghi không hợp lệ.');
        if (rawRecord.backupType === 'knowledge-version' && header.version >= 2) {
          const version = rawRecord.version as GenerationVersionRecord;
          if (rawRecord.source !== 'version' || !isValidVersionRecord(version) ||
            rawRecord.id !== JSON.stringify([version.source, version.recordId, version.versionId])) {
            throw new Error('Backup chứa phiên bản kiến thức không hợp lệ.');
          }
          yield { type: 'version', rawRecord: rawRecord as StagedBackupEntry, version };
        } else if (rawRecord.backupType === 'knowledge-review' && header.version >= 2) {
          const proposal = rawRecord.proposal as GenerationReviewProposal;
          if (rawRecord.source !== 'review' || !isValidReviewProposal(proposal) ||
            rawRecord.id !== proposal.proposalId) {
            throw new Error('Backup chứa đề xuất rà soát không hợp lệ.');
          }
          yield { type: 'review', rawRecord: rawRecord as StagedBackupEntry, proposal };
        } else {
          const source = rawRecord.source;
          if (typeof source !== 'string' || !KNOWLEDGE_SOURCES.includes(source as KnowledgeBackupSource)) {
            throw new Error('Backup chứa nguồn kiến thức không hợp lệ.');
          }
          if (!allowedSources.includes(source)) {
            throw new Error(`Backup chứa nguồn "${source}" không nằm trong danh sách thay thế.`);
          }
          yield {
            type: 'record',
            source: source as KnowledgeBackupSource,
            record: normalizeKnowledgeRecord(rawRecord, source) as StagedBackupEntry,
          };
        }
      }
      chunkIndex += 1;
      continue;
    }

    if (item.type === 'end') {
      if (end) throw new Error('Backup chứa nhiều manifest kết thúc.');
      end = item as unknown as StreamBackupEnd;
      continue;
    }
    throw new Error('Backup chứa loại dòng không được hỗ trợ.');
  }

  if (!sawAnyLine) {
    throw new Error('Tệp backup streaming rỗng hoặc không có dữ liệu.');
  }
  if (!header || !end || end.chunks !== chunkIndex || end.records !== totalItems ||
    end.rootChecksum !== chain) {
    throw new Error('Manifest cuối backup không khớp; dữ liệu có thể bị thiếu hoặc bị sửa đổi.');
  }

  yield {
    type: 'complete',
    version: header.version,
    chunks: chunkIndex,
    records: totalItems,
    rootChecksum: chain,
  };
}

async function startStagedRestore(db: SqliteDatabase, restoreId: string) {
  sqliteSetMetadataValue(db, `restore:${restoreId}`, {
    restoreId,
    state: 'receiving',
    startedAt: new Date().toISOString(),
  });
}

async function finalizeStagedRestore(
  db: SqliteDatabase,
  restoreId: string,
  totalRecords: number,
  metadataValue: Record<string, unknown>,
) {
  const stagedCount = sqliteCountStagedRestore(db, restoreId);
  if (stagedCount !== totalRecords) {
    throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
  }
  sqliteSetMetadataValue(db, `restore:${restoreId}`, {
    restoreId,
    state: 'staged',
    records: totalRecords,
    ...metadataValue,
  });
}

/**
 * @returns {Promise<{ restoreId: string, records: number, chunks: number, rootChecksum: string, state: 'staged' }>}
 */
export async function stageKnowledgeRestore(file: ReadableBackupFile, {
  batchSize = 250,
  onProgress,
}: {
  batchSize?: number;
  onProgress?: BackupProgressCallback;
} = {}): Promise<StagedRestoreResult> {
  const remote = invokeBackup('stageKnowledgeRestore', [file, { batchSize, onProgress }]);
  if (remote) return remote;
  validateBatchSize(batchSize, { min: 1, max: 1000 });
  const db = await requireBackupSqliteDb();
  const restoreId = createUniqueId('restore');
  let totalRecords = 0;
  let staged: StagedBackupEntry[] = [];
  let summary: StreamBackupComplete | null = null;
  let currentChunk = 0;

  await startStagedRestore(db, restoreId);
  onProgress?.({ stage: 'verify', processed: 0, total: 0, chunks: 0 });

  try {
    for await (const entry of iterateVerifiedStreamRecords(file)) {
      if (entry.type === 'complete') {
        summary = entry;
        break;
      }
      staged.push(entry.type === 'record' ? entry.record : entry.rawRecord);
      if (staged.length >= batchSize) {
        await putStagedBatch(db, restoreId, staged);
        totalRecords += staged.length;
        currentChunk += 1;
        staged = [];
        onProgress?.({ stage: 'stage', processed: totalRecords, total: 0, chunks: currentChunk });
      }
    }
    if (staged.length) {
      await putStagedBatch(db, restoreId, staged);
      totalRecords += staged.length;
      staged = [];
      onProgress?.({ stage: 'stage', processed: totalRecords, total: totalRecords, chunks: currentChunk });
    }
    if (!summary) {
      throw new Error('Backup streaming thiếu manifest kết thúc.');
    }

    await finalizeStagedRestore(db, restoreId, totalRecords, {
      version: summary.version,
      chunks: summary.chunks,
      rootChecksum: summary.rootChecksum,
    });
    return {
      restoreId,
      records: totalRecords,
      chunks: summary.chunks,
      rootChecksum: summary.rootChecksum,
      state: 'staged',
    };
  } catch (error) {
    return discardAfterRestoreFailure(restoreId, error);
  }
}

/**
 * @param {{ records: Record<string, unknown>[], history?: { versions?: Record<string, unknown>[], reviews?: Record<string, unknown>[] } }} snapshot
 * @param {{ batchSize?: number, onProgress?: (progress: { stage: string, processed: number, total: number }) => void }} [options]
 * @returns {Promise<{ restoreId: string, records: number, chunks: number, state: 'staged' }>}
 */
export async function stageKnowledgeRecordsRestore({
  records,
  history = {},
}: {
  records: unknown[];
  history?: { versions?: unknown[]; reviews?: unknown[] };
}, {
  batchSize = 250,
  onProgress,
}: {
  batchSize?: number;
  onProgress?: BackupProgressCallback;
} = {}): Promise<StagedRestoreResult> {
  const remote = invokeBackup('stageKnowledgeRecordsRestore', [
    { records, history },
    { batchSize, onProgress },
  ]);
  if (remote) return remote;
  if (!Array.isArray(records) || !Number.isInteger(batchSize) ||
    batchSize < 1 || batchSize > 1000) {
    throw new TypeError('Dữ liệu hoặc batchSize khôi phục không hợp lệ.');
  }
  const versions = history.versions ?? [];
  const reviews = history.reviews ?? [];
  if (!Array.isArray(versions) || !versions.every(isValidVersionRecord) ||
    !Array.isArray(reviews) || !reviews.every(isValidReviewProposal)) {
    throw new TypeError('Lịch sử kiến thức trong backup không hợp lệ.');
  }

  const versionRecords = versions as GenerationVersionRecord[];
  const reviewRecords = reviews as GenerationReviewProposal[];
  const expectedTotal = records.length + versionRecords.length + reviewRecords.length;
  const db = await requireBackupSqliteDb();
  const restoreId = createUniqueId('restore');
  await startStagedRestore(db, restoreId);
  onProgress?.({ stage: 'stage', processed: 0, total: expectedTotal });

  let totalRecords = 0;
  let batch: StagedBackupEntry[] = [];
  const stage = async (record: StagedBackupEntry) => {
    batch.push(record);
    if (batch.length < batchSize) return;
    await putStagedBatch(db, restoreId, batch);
    totalRecords += batch.length;
    batch = [];
    onProgress?.({ stage: 'stage', processed: totalRecords, total: expectedTotal });
  };

  try {
    for (const rawRecord of records) {
      const candidate = asUnknownRecord(rawRecord);
      const source = candidate?.source;
      if (!candidate || typeof source !== 'string' || !KNOWLEDGE_SOURCES.includes(source as KnowledgeBackupSource)) {
        throw new Error('Backup chứa nguồn kiến thức không hợp lệ.');
      }
      await stage(normalizeKnowledgeRecord(candidate, source) as StagedBackupEntry);
    }
    for (const version of versionRecords) {
      await stage({
        source: 'version',
        id: JSON.stringify([version.source, version.recordId, version.versionId]),
        backupType: 'knowledge-version',
        version,
      });
    }
    for (const proposal of reviewRecords) {
      await stage({
        source: 'review',
        id: proposal.proposalId,
        backupType: 'knowledge-review',
        proposal,
      });
    }
    if (batch.length) {
      await putStagedBatch(db, restoreId, batch);
      totalRecords += batch.length;
      batch = [];
    }

    const chunks = Math.ceil(totalRecords / batchSize);
    await finalizeStagedRestore(db, restoreId, totalRecords, { chunks });
    return {
      restoreId,
      records: totalRecords,
      chunks,
      state: 'staged',
    };
  } catch (error) {
    return discardAfterRestoreFailure(restoreId, error);
  }
}

function deleteStagedRestoreRows(db: SqliteDatabase, restoreId: string) {
  return sqliteDeleteStagedRestoreRows(db, restoreId);
}

function cleanupCommittedRestore(db: SqliteDatabase, restoreId: string) {
  deleteStagedRestoreRows(db, restoreId);
  sqliteDeleteMetadataValue(db, 'restore:cleanup:' + restoreId);
}

export async function discardStagedKnowledgeRestore(restoreId: string) {
  const remote = invokeBackup('discardStagedKnowledgeRestore', [restoreId]);
  if (remote) return remote;
  if (typeof restoreId !== 'string' || !restoreId.startsWith('restore-')) return false;
  const db = await requireBackupSqliteDb();
  deleteStagedRestoreRows(db, restoreId);
  sqliteDeleteMetadataValue(db, 'restore:' + restoreId);
  return true;
}

async function preserveUnreplacedSourcesAndLocalHistory({
  db,
  targetGenerationId,
  replaceSources,
  sourceCounts,
  pinnedGenerationId,
}: {
  db: SqliteDatabase;
  targetGenerationId: string;
  replaceSources: RestoreSources;
  sourceCounts: Record<string, number>;
  pinnedGenerationId: string | null;
}) {
  if (!pinnedGenerationId) {
    return { preservedRecords: 0, preservedVersions: 0, preservedReviews: 0 };
  }

  let preservedRecords = 0;
  for (const source of KNOWLEDGE_SOURCES) {
    if (replaceSources.includes(source)) continue;
    let afterId: string | null = null;
    while (true) {
      const page = sqliteGetPage(db, pinnedGenerationId, {
        source,
        afterId,
        limit: 200,
        approvedOnly: false,
      });
      if (page.records.length) {
        const res = await sqlitePutRecordsToGeneration(db, targetGenerationId, page.records, {
          source,
          conflictPolicy: 'skip',
          batchSize: Math.max(200, page.records.length),
          prenormalized: true,
        });
        preservedRecords += res.written;
        sourceCounts[source] = (sourceCounts[source] || 0) + res.written;
      }
      if (!page.hasMore) break;
      afterId = page.nextCursor;
    }
  }

  let preservedVersions = 0;
  let afterKey: string[] | null = null;
  while (true) {
    const page = sqliteGetVersionPage(db, pinnedGenerationId, { afterKey, limit: 500 });
    if (page.records.length) {
      const res = sqlitePutVersionsToGeneration(db, targetGenerationId, page.records, { ignoreConflicts: true });
      preservedVersions += res.written;
    }
    if (!page.hasMore) break;
    afterKey = page.nextCursor;
  }

  let preservedReviews = 0;
  let afterReviewId: string | null = null;
  while (true) {
    const page = sqliteGetReviewPage(db, pinnedGenerationId, { afterId: afterReviewId, limit: 500 });
    if (page.records.length) {
      const res = sqlitePutReviewProposalsToGeneration(db, targetGenerationId, page.records, { ignoreConflicts: true });
      preservedReviews += res.written;
    }
    if (!page.hasMore) break;
    afterReviewId = page.nextCursor;
  }

  return { preservedRecords, preservedVersions, preservedReviews };
}

/**
 * Streaming restore directly into an isolated `'building'` generation without
 * staging double-copies or blocking active reads/writes until atomic pointer switch.
 *
 * @param {Blob | File} file
 * @param {{
 *   batchSize?: number,
 *   replaceSources?: ('bundled' | 'custom' | 'learned' | 'pack')[],
 *   retainCount?: number,
 *   reason?: string,
 * }} [options]
 */
export async function restoreKnowledgeStreamToGeneration(file: ReadableBackupFile, {
  batchSize = 250,
  replaceSources = KNOWLEDGE_SOURCES,
  retainCount = 1,
  reason = 'streaming-restore',
}: RestoreStreamOptions = {}) {
  const remote = invokeBackup('restoreKnowledgeStreamToGeneration', [
    file,
    { batchSize, replaceSources, retainCount, reason },
  ]);
  if (remote) return remote;
  validateBatchSize(batchSize, { min: 1, max: 1000 });
  validateReplaceSources(replaceSources);
  if (!Number.isInteger(retainCount) || retainCount < 0 || retainCount > 10) {
    throw new RangeError('retainCount phải nằm trong khoảng 0–10.');
  }

  if (file?.size != null && file.size > 0) {
    await checkStorageQuotaForBytes(file.size * 2, { safetyFactor: 1.0 });
  }

  const db = await requireBackupSqliteDb();
  const currentCutover = sqliteReadCutoverConfig(db);
  const currentPointer = sqliteReadActivePointer(db);
  const pinnedGenerationId = currentCutover?.mode === 'generation' ? (currentPointer?.generationId || null) : null;

  const generationId = createUniqueId('gen-restore');
  sqliteCreateBuildingGeneration(db, {
    generationId,
    parentGenerationId: pinnedGenerationId,
    reason,
  });

  let recordBatch: StagedBackupEntry[] = [];
  let versionBatch: GenerationVersionRecord[] = [];
  let reviewBatch: GenerationReviewProposal[] = [];
  let summary: StreamBackupComplete | null = null;
  let expectedRecordCount = 0;
  let expectedVersionCount = 0;
  let expectedReviewCount = 0;
  const expectedSourceCounts = Object.fromEntries(KNOWLEDGE_SOURCES.map((source) => [source, 0]));

  const flushBatches = async () => {
    if (recordBatch.length) {
      const currentBatch = recordBatch;
      recordBatch = [];
      const res = await sqlitePutRecordsToGeneration(db, generationId, currentBatch, {
        conflictPolicy: 'skip',
        respectVerified: false,
        batchSize: Math.max(batchSize, currentBatch.length),
      });
      if (res.skipped > 0) {
        throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
      }
      expectedRecordCount += res.written;
    }
    if (versionBatch.length) {
      const currentBatch = versionBatch;
      versionBatch = [];
      const res = sqlitePutVersionsToGeneration(db, generationId, currentBatch);
      if (res.skipped > 0) {
        throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
      }
      expectedVersionCount += res.written;
    }
    if (reviewBatch.length) {
      const currentBatch = reviewBatch;
      reviewBatch = [];
      const res = sqlitePutReviewProposalsToGeneration(db, generationId, currentBatch);
      if (res.skipped > 0) {
        throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
      }
      expectedReviewCount += res.written;
    }
  };

  try {
    for await (const entry of iterateVerifiedStreamRecords(file, { allowedSources: replaceSources })) {
      if (entry.type === 'complete') {
        summary = entry;
        break;
      }
      if (entry.type === 'version') {
        versionBatch.push(entry.version);
      } else if (entry.type === 'review') {
        reviewBatch.push(entry.proposal);
      } else {
        expectedSourceCounts[entry.source] += 1;
        recordBatch.push(entry.record);
      }
      if (recordBatch.length + versionBatch.length + reviewBatch.length >= batchSize) {
        await flushBatches();
      }
    }

    if (!summary) {
      throw new Error('Backup streaming không có manifest kết thúc.');
    }
    await flushBatches();

    const preserved = await preserveUnreplacedSourcesAndLocalHistory({
      db,
      targetGenerationId: generationId,
      replaceSources,
      sourceCounts: expectedSourceCounts,
      pinnedGenerationId,
    });
    expectedRecordCount += preserved.preservedRecords;
    expectedVersionCount += preserved.preservedVersions;
    expectedReviewCount += preserved.preservedReviews;

    const ready = await sqliteMarkGenerationReady(db, generationId, {
      expectedRecordCount,
      expectedVersionCount,
      expectedReviewCount,
      sourceCounts: expectedSourceCounts,
    });

    const completedAt = new Date().toISOString();
    const pointer = sqliteActivateGeneration(db, generationId, {
      activatedAt: completedAt,
      cutover: { reason },
      checkWriteBarrier: true,
      extraMetadataPuts: [{
        key: 'restore:last-success',
        value: {
          restoreId: generationId,
          generationId,
          records: summary.records,
          generationRecords: ready.recordCount,
          completedAt,
        },
      }],
    });

    try {
      sqliteCleanupOldGenerations(db, { retainCount });
    } catch {
      // Retention sweep failures do not roll back an already-activated generation.
    }

    return {
      committed: true,
      generationId,
      pointerRevision: pointer.revision,
      records: ready.recordCount,
      versionCount: ready.versionCount,
      reviewCount: ready.reviewCount,
      chunks: summary.chunks,
      rootChecksum: summary.rootChecksum,
    };
  } catch (error) {
    try {
      sqliteDeleteGenerationById(db, generationId);
    } catch {
      // Best-effort cleanup of the failed building generation.
    }
    throw error;
  }
}

async function commitStagedRestoreToGeneration(db: SqliteDatabase, restoreId: string, {
  replaceSources = KNOWLEDGE_SOURCES,
  retainCount = 1,
}: CommitStagedRestoreOptions = {}) {
  const currentCutover = sqliteReadCutoverConfig(db);
  const currentPointer = sqliteReadActivePointer(db);
  const pinnedGenerationId = currentCutover?.mode === 'generation' ? (currentPointer?.generationId || null) : null;

  const journal = sqliteGetMetadataValue(db, `restore:${restoreId}`) as RestoreJournal | null | undefined;
  if (!journal || journal.state !== 'staged') {
    throw new Error('Phiên khôi phục staging không hợp lệ hoặc chưa sẵn sàng.');
  }
  const stagedCount = sqliteCountStagedRestore(db, restoreId);
  if (stagedCount !== journal.records) {
    throw new Error('Số lượng bản ghi trong staging không khớp với manifest.');
  }

  const generationId = createUniqueId('gen-staged');
  sqliteCreateBuildingGeneration(db, {
    generationId,
    parentGenerationId: pinnedGenerationId,
    reason: 'staged-restore',
  });

  let expectedRecordCount = 0;
  let expectedVersionCount = 0;
  let expectedReviewCount = 0;
  const expectedSourceCounts = Object.fromEntries(KNOWLEDGE_SOURCES.map((source) => [source, 0]));

  try {
    let after: { source: string; id: string } | null = null;
    while (true) {
      const rows = sqliteReadStagedRestorePage(db, restoreId, after, 500);
      if (!rows.length) break;

      const records: StagedBackupEntry[] = [];
      const versions: GenerationVersionRecord[] = [];
      const reviews: GenerationReviewProposal[] = [];
      for (const row of rows) {
        const stagedRecord = row.record;
        if (stagedRecord.backupType === 'knowledge-version') {
          versions.push(stagedRecord.version as GenerationVersionRecord);
        } else if (stagedRecord.backupType === 'knowledge-review') {
          reviews.push(stagedRecord.proposal as GenerationReviewProposal);
        } else {
          const stagedSource = stagedRecord.source;
          if (typeof stagedSource !== 'string' || !replaceSources.includes(stagedSource)) {
            throw new Error(`Staging chứa nguồn "${String(stagedSource)}" không nằm trong danh sách thay thế.`);
          }
          expectedSourceCounts[stagedSource] += 1;
          records.push(stagedRecord as StagedBackupEntry);
        }
      }

      if (records.length) {
        const res = await sqlitePutRecordsToGeneration(db, generationId, records, {
          conflictPolicy: 'skip',
          respectVerified: false,
          batchSize: Math.max(250, records.length),
        });
        if (res.skipped > 0) throw new Error('Staging chứa bản ghi bị trùng.');
        expectedRecordCount += res.written;
      }
      if (versions.length) {
        const res = sqlitePutVersionsToGeneration(db, generationId, versions);
        if (res.skipped > 0) throw new Error('Staging chứa phiên bản bị trùng.');
        expectedVersionCount += res.written;
      }
      if (reviews.length) {
        const res = sqlitePutReviewProposalsToGeneration(db, generationId, reviews);
        if (res.skipped > 0) throw new Error('Staging chứa đề xuất rà soát bị trùng.');
        expectedReviewCount += res.written;
      }

      const last = rows[rows.length - 1];
      after = { source: last.source, id: last.id };
    }

    const preserved = await preserveUnreplacedSourcesAndLocalHistory({
      db,
      targetGenerationId: generationId,
      replaceSources,
      sourceCounts: expectedSourceCounts,
      pinnedGenerationId,
    });
    expectedRecordCount += preserved.preservedRecords;
    expectedVersionCount += preserved.preservedVersions;
    expectedReviewCount += preserved.preservedReviews;

    const ready = await sqliteMarkGenerationReady(db, generationId, {
      expectedRecordCount,
      expectedVersionCount,
      expectedReviewCount,
      sourceCounts: expectedSourceCounts,
    });
    const completedAt = new Date().toISOString();
    const pointer = sqliteActivateGeneration(db, generationId, {
      activatedAt: completedAt,
      cutover: { reason: 'staged-restore' },
      checkWriteBarrier: true,
      extraMetadataPuts: [
        {
          key: 'restore:last-success',
          value: { restoreId, generationId, records: journal.records, completedAt },
        },
        {
          key: `restore:cleanup:${restoreId}`,
          value: { restoreId, state: 'cleanup', completedAt },
        },
      ],
      deleteMetadataKeys: [`restore:${restoreId}`],
    });

    try {
      cleanupCommittedRestore(db, restoreId);
    } catch {
      // Staged-row cleanup failures do not roll back an activated generation.
    }
    try {
      sqliteCleanupOldGenerations(db, { retainCount });
    } catch {
      // Retention sweep failures do not roll back an already-activated generation.
    }
    return {
      restoreId,
      committed: true,
      generationId,
      previousGenerationId: pinnedGenerationId,
      pointerRevision: pointer.revision,
      records: ready.recordCount,
    };
  } catch (error) {
    try {
      sqliteDeleteGenerationById(db, generationId);
    } catch {
      // Best-effort cleanup of the failed building generation.
    }
    throw error;
  }
}

/**
 * @param {string} restoreId
 * @param {{ replaceSources?: ('bundled' | 'custom' | 'learned' | 'pack')[], retainCount?: number }} [options]
 */
export async function commitStagedKnowledgeRestore(restoreId: string, {
  replaceSources = KNOWLEDGE_SOURCES,
  retainCount = 1,
}: CommitStagedRestoreOptions = {}) {
  const remote = invokeBackup('commitStagedKnowledgeRestore', [
    restoreId,
    { replaceSources, retainCount },
  ]);
  if (remote) return remote;
  if (typeof restoreId !== 'string' || !restoreId.startsWith('restore-')) {
    throw new TypeError('Mã phiên khôi phục không hợp lệ.');
  }
  validateReplaceSources(replaceSources);
  const db = await requireBackupSqliteDb();
  sqliteAssertWriteBarrierClear(db);
  return commitStagedRestoreToGeneration(db, restoreId, {
    replaceSources,
    retainCount,
  });
}

export async function getKnowledgeRestoreStatus(restoreId: string): Promise<RestoreJournal> {
  const remote = invokeBackup('getKnowledgeRestoreStatus', [restoreId]);
  if (remote) return remote;
  const db = await requireBackupSqliteDb();
  const journal = sqliteGetMetadataValue(db, `restore:${restoreId}`);
  return (journal && typeof journal === 'object' && !Array.isArray(journal)
    ? journal
    : null) as RestoreJournal;
}


export async function cleanupIncompleteKnowledgeRestores({ olderThanMs = 24 * 60 * 60 * 1000 }: { olderThanMs?: number } = {}) {
  const remote = invokeBackup('cleanupIncompleteKnowledgeRestores', [{ olderThanMs }]);
  if (remote) return remote;
  if (!Number.isFinite(olderThanMs) || olderThanMs < 0) {
    throw new RangeError('olderThanMs phải là số không âm.');
  }
  const db = await requireBackupSqliteDb();
  const all = sqliteListMetadataEntries(db);
  const cutoff = Date.now() - olderThanMs;
  const journalValues = all
    .map((entry) => entry.value)
    .filter((value): value is RestoreJournal => Boolean(
      value && typeof value === 'object' && !Array.isArray(value)
    ));
  const staleIds = new Set(journalValues
    .filter((value) => value.state === 'receiving' &&
      Date.parse(value.startedAt || '') < cutoff)
    .map((value) => value.restoreId)
    .filter((id): id is string => typeof id === 'string'));
  const cleanupIds = new Set(journalValues
    .filter((value) => value.state === 'cleanup' && value.restoreId)
    .map((value) => value.restoreId)
    .filter((id): id is string => typeof id === 'string'));

  for (const restoreId of staleIds) {
    deleteStagedRestoreRows(db, restoreId);
    sqliteDeleteMetadataValue(db, 'restore:' + restoreId);
  }
  for (const restoreId of cleanupIds) {
    cleanupCommittedRestore(db, restoreId);
  }

  let cleanedGenerations = 0;
  {
    const pointer = sqliteReadActivePointer(db);
    const manifests = sqliteListGenerations(db);
    const manifestMap = new Map(manifests.map((manifest) => [manifest.generationId, manifest]));
    const activeId = pointer?.generationId || null;

    const genCleanupIds = new Set(all
      .filter((entry) => entry.key.startsWith(GENERATION_CLEANUP_PREFIX))
      .map((entry) => {
        const value = entry.value;
        const generationId = value && typeof value === 'object' && !Array.isArray(value)
          ? (value as { generationId?: unknown }).generationId
          : null;
        return typeof generationId === 'string' && generationId
          ? generationId
          : entry.key.slice(GENERATION_CLEANUP_PREFIX.length);
      })
      .filter((id): id is string => typeof id === 'string' && id.length > 0));

    const staleRestoreGenIds = manifests
      .filter((manifest) =>
        manifest.generationId !== activeId &&
        (
          manifest.state === 'deleting' ||
          (['building', 'validating'].includes(manifest.state) &&
            (manifest.reason === 'streaming-restore' || manifest.reason === 'staged-restore') &&
            Date.parse(manifest.createdAt || '') < cutoff)
        ))
      .map((manifest) => manifest.generationId);

    const targets = new Set([...genCleanupIds, ...staleRestoreGenIds]);
    for (const genId of targets) {
      if (genId === activeId) continue;
      if (manifestMap.has(genId)) {
        let deleted = false;
        try {
          deleted = sqliteDeleteGenerationById(db, genId);
        } catch {
          deleted = false;
        }
        if (deleted) cleanedGenerations += 1;
      } else if (genCleanupIds.has(genId)) {
        sqliteDeleteMetadataValue(db, `${GENERATION_CLEANUP_PREFIX}${genId}`);
        cleanedGenerations += 1;
      }
    }
  }

  return staleIds.size + cleanupIds.size + cleanedGenerations;
}

// ---- Backup orchestration and UI-facing management (merged from backupService.js) ----

async function loadKnowledgeHistory() {
  const [versions, reviews] = await Promise.all([
    collectPaginatedRecords((afterKey: string[] | null) => getKnowledgeVersionPage({ afterKey, limit: 500 })),
    collectPaginatedRecords((afterId: string | null) => getKnowledgeReviewPage({ afterId, limit: 500 })),
  ]);
  return { versions, reviews };
}

const BACKUP_EXPORT_PAGE_SIZE = 200;

async function readKnowledgeSourceRecords(source: string) {
  return collectPaginatedRecords((afterId: string | null) => getKnowledgePage({
    source,
    afterId,
    limit: BACKUP_EXPORT_PAGE_SIZE,
  }));
}

/**
 * @param {Record<string, unknown>} knowledgeData
 * @param {Storage} [storage]
 * @param {{ onProgress?: (progress: Record<string, unknown>) => void, onWarnings?: (warnings: string[]) => void }} [options]
 */
export async function exportFullBackup(
  knowledgeData: unknown,
  storage: StorageLike | null | undefined,
  {
    onProgress,
    onWarnings,
  }: {
    onProgress?: (progress: BackupProgressInfo) => void;
    onWarnings?: (warnings: string[]) => void;
  } = {},
) {
  let completed = 0;
  const totalSteps = 3;
  const track = async <T>(label: string, task: Promise<T>): Promise<T> => {
    onProgress?.({ stage: 'load', processed: completed, total: totalSteps, label });
    const value = await task;
    completed += 1;
    onProgress?.({ stage: 'load', processed: completed, total: totalSteps, label });
    return value;
  };
  const [customRecords, learnedRecords, history] = await Promise.all([
    track('Đang đọc kho tùy chỉnh...', readKnowledgeSourceRecords('custom')),
    track('Đang đọc kiến thức đã học...', readKnowledgeSourceRecords('learned')),
    track('Đang đọc lịch sử phiên bản và rà soát...', loadKnowledgeHistory()),
  ]);
  onProgress?.({ stage: 'pack', processed: totalSteps, total: totalSteps, label: 'Đang đóng gói tệp backup...' });
  const storageOverrides = {
    [CUSTOM_KNOWLEDGE_KEY]: customRecords,
    [CUSTOM_KNOWLEDGE_BASE_KEY]: null,
    [LEARNED_KEY]: learnedRecords,
  };
  const warnings: string[] = [];
  const backup = createFullBackup(knowledgeData, storage, storageOverrides, history, {
    onWarning: (warning: string) => warnings.push(warning),
  });
  if (warnings.length) {
    onWarnings?.(warnings);
  }
  return backup;
}


/**
 * @param {{
 *   storage: Record<string, unknown>,
 *   bundledKnowledge: { qaData: Record<string, unknown>[] },
 *   knowledgeHistory: { versions: Record<string, unknown>[], reviews: Record<string, unknown>[] },
 * }} backup
 * @param {Record<string, unknown>} currentKnowledge
 * @param {{ storage?: Storage, onProgress?: (progress: Record<string, unknown>) => void }} [options]
 */
export async function restoreFullBackupData(
  backup: FullBackupData,
  currentKnowledge: unknown,
  {
    storage,
    onProgress,
  }: {
    storage?: StorageLike | null;
    onProgress?: BackupProgressCallback;
  } = {},
) {
  void currentKnowledge;
  const previousLocalSnapshot = captureLocalBackupSnapshot(storage);
  if (!previousLocalSnapshot) {
    throw new Error('Không thể truy cập localStorage để chuẩn bị khôi phục backup.');
  }
  const restoredCustom = backup.storage[CUSTOM_KNOWLEDGE_KEY] ?? [];
  const restoredLearned = backup.storage[LEARNED_KEY] ?? [];
  if (!Array.isArray(restoredCustom) || !Array.isArray(restoredLearned)) {
    throw new TypeError('Backup thiếu danh sách kiến thức cần khôi phục.');
  }
  const stagedRecords = new Array(
    backup.bundledKnowledge.qaData.length + restoredCustom.length + restoredLearned.length,
  );
  let writeCursor = 0;
  const sourceLists: Array<[string, BackupRecord[]]> = [
    ['bundled', backup.bundledKnowledge.qaData],
    ['custom', restoredCustom],
    ['learned', restoredLearned],
  ];
  for (const [source, list] of sourceLists) {
    for (let index = 0; index < list.length; index += 1) {
      const record = list[index];
      stagedRecords[writeCursor] = record.source === source ? record : { ...record, source };
      writeCursor += 1;
    }
  }
  const staged = await stageKnowledgeRecordsRestore({
    records: stagedRecords,
    history: backup.knowledgeHistory,
  }, {
    onProgress,
  });

  let committedResult: Awaited<ReturnType<typeof commitStagedKnowledgeRestore>> | null = null;
  try {
    onProgress?.({
      stage: 'commit',
      processed: staged.records,
      total: staged.records,
      label: 'Đang áp dụng dữ liệu khôi phục vào kho kiến thức...',
    });
    committedResult = await commitStagedKnowledgeRestore(staged.restoreId, {
      replaceSources: ['bundled', 'custom', 'learned'],
      retainCount: 1,
    });
    if (!restoreFullBackup(backup, storage)) {
      throw new Error('Không thể ghi dữ liệu hội thoại/cài đặt vào localStorage.');
    }
    return {
      committed: true,
      stagedRecords: staged.records,
      generationId: committedResult.generationId,
    };
  } catch (restoreError) {
    const rollbackFailures: string[] = [];
    if (!restoreLocalBackupSnapshot(previousLocalSnapshot, storage)) {
      rollbackFailures.push('không thể khôi phục localStorage');
    }
    if (committedResult?.committed) {
      if (committedResult.previousGenerationId) {
        await rollbackActiveGeneration(committedResult.previousGenerationId).catch((error) => {
          rollbackFailures.push(formatErrorMessage(error, 'không thể hoàn tác Generation'));
        });
      }
    } else {
      await discardStagedKnowledgeRestore(staged.restoreId).catch((error) => {
        rollbackFailures.push(formatErrorMessage(error, 'không thể dọn dữ liệu staging'));
      });
    }
    if (rollbackFailures.length) {
      throw new Error(
        `Khôi phục backup thất bại; ${rollbackFailures.join('; ')}. ` +
        `Lỗi gốc: ${formatErrorMessage(restoreError)}`,
        { cause: restoreError }
      );
    }
    throw restoreError;
  }
}

export function createBackupManagement({
  knowledgeData,
  setKnowledgeSnapshot,
  setMessages,
  refreshAfterFullRestore,
  refreshLearnedKnowledge,
  refreshReviewProposals,
  clearExportReview,
  appendBotReply,
  setBackupProgress,
  setBackupNotice,
  setPendingBackupConfirm,
  setShowLearningManager,
}: BackupManagementOptions) {
  let activePendingBackup: PendingBackup | null = null;
  let isCommitting = false;

  const reportBackupProgress = (progress: BackupProgressInfo | null) => {
    setBackupProgress?.(progress ? { active: true, ...progress } : null);
  };

  const handleBackupExport = async () => {
    setBackupNotice?.(null);
    reportBackupProgress({
      stage: 'load',
      processed: 0,
      total: 3,
      label: 'Đang chuẩn bị dữ liệu backup...',
    });
    try {
      const exportWarnings: string[] = [];
      const backup = await exportFullBackup(knowledgeData, undefined, {
        onProgress: (progress: BackupProgressInfo) => reportBackupProgress(progress),
        onWarnings: (warnings: string[]) => exportWarnings.push(...warnings),
      });
      await downloadJsonFileAsync(backup, 'demi-backup.json');
      const baseMessage = 'Đã tạo backup Demi đầy đủ: dữ liệu gốc, kiến thức đã học, kho tùy chỉnh, hội thoại, câu hỏi chưa biết, lịch sử và cài đặt.';
      const warningNote = exportWarnings.length
        ? `\n\nLưu ý nhẹ: Một số dữ liệu cũ đã được tự động chuẩn hóa hoặc lọc bỏ khi đóng gói (${exportWarnings.join('; ')}).`
        : '';
      if (exportWarnings.length) {
        setBackupNotice?.({
          type: 'warning',
          title: 'Lưu ý nhẹ khi xuất backup',
          message: `Một số bản ghi lỗi hoặc dữ liệu cũ đã được lọc bỏ/chuẩn hóa trong tệp xuất (${exportWarnings.join('; ')}). Dữ liệu gốc trên thiết bị vẫn được giữ nguyên.`,
          warnings: exportWarnings,
        });
      }
      appendBotReply(`${baseMessage}${warningNote}`);
    } catch (error) {
      appendBotReply(`Không tạo được backup: ${formatErrorMessage(error)}`);
    } finally {
      reportBackupProgress(null);
    }
  };

  const handleStreamingBackupExport = async () => {
    try {
      const filePicker = window as Window & { showSaveFilePicker?: (options: SaveFilePickerOptions) => Promise<SaveFilePickerHandle> };
      if (typeof filePicker.showSaveFilePicker !== 'function') {
        throw new Error('Trình duyệt chưa hỗ trợ ghi tệp streaming trực tiếp. Hãy dùng Chrome hoặc Edge bản mới.');
      }
      const handle = await filePicker.showSaveFilePicker({
        suggestedName: 'demi-knowledge-backup.ndjson',
        types: [{ description: 'Demi streaming backup', accept: { 'application/x-ndjson': ['.ndjson'] } }],
      });
      reportBackupProgress({
        stage: 'stream-export',
        processed: 0,
        total: 0,
        label: 'Đang xuất backup streaming và tính checksum...',
      });
      const writable = await handle.createWritable();
      await createKnowledgeBackupStream({
        onProgress: (progress: BackupProgressInfo) => {
          const processed = Number(progress?.processed) || 0;
          const total = Number(progress?.total) || 0;
          const chunks = Number(progress?.chunks) || 0;
          reportBackupProgress({
            stage: 'stream-export',
            processed,
            total,
            label: `Đang xuất backup streaming (${formatLocaleCount(processed)}${total ? `/${formatLocaleCount(total)}` : ''} bản ghi · ${formatLocaleCount(chunks)} chunk)...`,
          });
        },
      }).pipeTo(writable);
      appendBotReply('Đã xuất backup streaming cho toàn bộ kho kiến thức và xác minh checksum từng chunk.');
    } catch (error) {
      if ((error as { name?: string } | null)?.name === 'AbortError') return;
      appendBotReply(`Không tạo được backup streaming: ${formatErrorMessage(error)}`);
    } finally {
      reportBackupProgress(null);
    }
  };

  const commitPendingFullBackup = async (pending: FullBackupPending) => {
    let committed = false;
    reportBackupProgress({
      stage: 'stage',
      processed: 0,
      total: pending.summary.original + pending.summary.learned,
      label: 'Đang chuẩn bị khôi phục backup Demi...',
    });
    try {
      await restoreFullBackupData(pending.backup, knowledgeData, {
        onProgress: (progress: BackupProgressInfo) => reportBackupProgress(progress),
      });
      committed = true;
      activePendingBackup = null;
      setPendingBackupConfirm?.(null);
      const signature = pending.signature ?? createKnowledgeSignature(pending.backup.bundledKnowledge);
      setKnowledgeSnapshot({ data: pending.backup.bundledKnowledge as BundledKnowledgeData, signature });
      setMessages(loadChatHistory());
      await refreshAfterFullRestore();
      clearExportReview();
      appendBotReply('Đã khôi phục backup Demi thành công. Toàn bộ dữ liệu được nạp lại và vẫn có thể sử dụng khi không có kết nối mạng.');
      return true;
    } catch (error) {
      appendBotReply(committed
        ? `Backup đã được khôi phục nhưng không làm mới được giao diện: ${formatErrorMessage(error)}`
        : `Không nhập được backup: ${formatErrorMessage(error)}`);
      return false;
    } finally {
      reportBackupProgress(null);
    }
  };

  const commitPendingStreamingBackup = async (pending: StreamingBackupPending) => {
    let committed = false;
    reportBackupProgress({
      stage: 'commit',
      processed: pending.staged.records,
      total: pending.staged.records,
      label: 'Đang áp dụng backup streaming vào kho kiến thức...',
    });
    try {
      await commitStagedKnowledgeRestore(pending.staged.restoreId);
      committed = true;
      await refreshLearnedKnowledge();
      await refreshReviewProposals();
      activePendingBackup = null;
      setPendingBackupConfirm?.(null);
      appendBotReply('Đã khôi phục kho kiến thức từ backup streaming trong một transaction SQLite nguyên tử. Lịch sử phiên bản và đề xuất rà soát được giữ lại hoặc bổ sung, không bị xóa.');
      return true;
    } catch (error) {
      let reportedError = error;
      if (!committed && pending.staged?.restoreId) {
        try {
          await discardStagedKnowledgeRestore(pending.staged.restoreId);
        } catch (cleanupError) {
          reportedError = new Error(
            `Không thể dọn dữ liệu khôi phục tạm: ${formatErrorMessage(cleanupError)}`,
            { cause: error }
          );
        }
      }
      activePendingBackup = null;
      setPendingBackupConfirm?.(null);
      appendBotReply(committed
        ? `Backup streaming đã được khôi phục nhưng không làm mới được giao diện: ${formatErrorMessage(reportedError)}`
        : `Không khôi phục được backup streaming; dữ liệu đang hoạt động được giữ nguyên: ${formatErrorMessage(reportedError)}`);
      return false;
    } finally {
      reportBackupProgress(null);
    }
  };

  const confirmPendingBackup = async (pendingArg?: PendingBackup | null) => {
    if (isCommitting) return false;
    const pending = pendingArg || activePendingBackup;
    if (!pending) return false;
    isCommitting = true;
    try {
      if (pending.kind === 'full-backup') {
        return await commitPendingFullBackup(pending);
      }
      if (pending.kind === 'streaming-backup') {
        return await commitPendingStreamingBackup(pending);
      }
      return false;
    } finally {
      isCommitting = false;
    }
  };

  const cancelPendingBackup = async (pendingArg?: PendingBackup | null) => {
    if (isCommitting) return;
    const pending = pendingArg || activePendingBackup;
    activePendingBackup = null;
    setPendingBackupConfirm?.(null);
    if (pending?.kind === 'streaming-backup' && pending.staged?.restoreId) {
      await discardStagedKnowledgeRestore(pending.staged.restoreId).catch(() => {});
    }
  };

  const discardSupersededPendingBackup = () => {
    if (activePendingBackup?.kind === 'streaming-backup' && activePendingBackup.staged?.restoreId) {
      const staleRestoreId = activePendingBackup.staged.restoreId;
      void discardStagedKnowledgeRestore(staleRestoreId).catch(() => {});
    }
    activePendingBackup = null;
  };

  const handleStreamingBackupImport = async (event: BackupImportEvent) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file || isCommitting) {
      input.value = '';
      return;
    }
    let staged: StagedRestoreResult | undefined;
    reportBackupProgress({
      stage: 'stage',
      processed: 0,
      total: 0,
      label: 'Đang đọc và xác minh checksum backup streaming...',
    });
    try {
      staged = await stageKnowledgeRestore(file, {
        onProgress: (progress: BackupProgressInfo) => {
          const records = Number(progress?.records ?? progress?.processed) || 0;
          const total = Number(progress?.total) || records;
          const chunks = Number(progress?.chunks) || 0;
          reportBackupProgress({
            stage: 'stage',
            processed: records,
            total,
            label: `Đang xác minh backup streaming (${formatLocaleCount(records)} bản ghi · ${formatLocaleCount(chunks)} chunk)...`,
          });
        },
      });
      const pending: PendingBackup = {
        kind: 'streaming-backup',
        fileName: file.name,
        staged,
      };
      if (setPendingBackupConfirm) {
        discardSupersededPendingBackup();
        activePendingBackup = pending;
        setPendingBackupConfirm(pending);
        setShowLearningManager?.(true);
        return;
      }
      const confirmed = window.confirm(
        `Đã kiểm tra backup streaming.\n- Bản ghi và lịch sử: ${staged.records}\n- Chunk: ${staged.chunks}\n- SHA-256 root: ${staged.rootChecksum}\n\nKhôi phục thay bản ghi kiến thức hiện tại; lịch sử phiên bản và rà soát trong backup được bổ sung, còn lịch sử sẵn có được giữ lại. Tiếp tục?`
      );
      if (!confirmed) {
        await discardStagedKnowledgeRestore(staged.restoreId);
        return;
      }
      await commitPendingStreamingBackup(pending);
    } catch (error) {
      let reportedError = error;
      if (staged?.restoreId) {
        try {
          await discardStagedKnowledgeRestore(staged.restoreId);
        } catch (cleanupError) {
          reportedError = new Error(
            `Không thể dọn dữ liệu khôi phục tạm: ${formatErrorMessage(cleanupError)}`,
            { cause: error }
          );
        }
      }
      appendBotReply(`Không khôi phục được backup streaming; dữ liệu đang hoạt động được giữ nguyên: ${formatErrorMessage(reportedError)}`);
    } finally {
      reportBackupProgress(null);
      input.value = '';
    }
  };

  const handleBackupImport = async (event: BackupImportEvent) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file || isCommitting) {
      input.value = '';
      return;
    }
    reportBackupProgress({
      stage: 'load',
      processed: 0,
      total: 1,
      label: 'Đang đọc và kiểm tra tệp backup JSON...',
    });
    try {
      if (file.size <= 0) throw new Error('Tệp backup rỗng hoặc không có dữ liệu.');
      if (file.size > MAX_KNOWLEDGE_PACK_BYTES) throw new Error('Tệp vượt quá giới hạn 32 MB.');
      const backup = parseFullBackup(await file.text());
      const summary = {
        schemaVersion: backup.schemaVersion,
        original: backup.bundledKnowledge.qaData.length,
        learned: Array.isArray(backup.storage[LEARNED_KEY]) ? backup.storage[LEARNED_KEY].length : 0,
        unknown: Array.isArray(backup.storage[UNKNOWN_QUESTIONS_KEY]) ? backup.storage[UNKNOWN_QUESTIONS_KEY].length : 0,
        chat: Array.isArray(backup.storage[CHAT_STORAGE_KEY]) ? backup.storage[CHAT_STORAGE_KEY].length : 0,
        versions: backup.knowledgeHistory.versions.length,
        reviews: backup.knowledgeHistory.reviews.length,
      };
      const pending: PendingBackup = {
        kind: 'full-backup',
        fileName: file.name,
        backup,
        summary,
      };
      if (setPendingBackupConfirm) {
        discardSupersededPendingBackup();
        activePendingBackup = pending;
        setPendingBackupConfirm(pending);
        setShowLearningManager?.(true);
        return;
      }
      const confirmed = window.confirm(
        `Khôi phục backup Demi phiên bản ${summary.schemaVersion}?\n- Kiến thức gốc: ${summary.original}\n- Kiến thức đã học: ${summary.learned}\n- Câu hỏi chưa biết: ${summary.unknown}\n- Hội thoại: ${summary.chat}\n- Phiên bản kiến thức: ${summary.versions}\n- Đề xuất rà soát: ${summary.reviews}\n\nDữ liệu hiện tại sẽ được thay bằng dữ liệu trong backup; lịch sử đã có được giữ và gộp. Bạn muốn tiếp tục?`
      );
      if (!confirmed) return;
      await confirmPendingBackup(pending);
    } catch (error) {
      appendBotReply(`Không nhập được backup: ${formatErrorMessage(error)}`);
    } finally {
      reportBackupProgress(null);
      input.value = '';
    }
  };

  return {
    handleBackupExport,
    handleStreamingBackupExport,
    handleStreamingBackupImport,
    handleBackupImport,
    confirmPendingBackup,
    cancelPendingBackup,
  };
}

