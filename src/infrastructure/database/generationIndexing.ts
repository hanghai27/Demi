import {
  KNOWLEDGE_SOURCES,
  assertValidKnowledgeSource,
  canonicalizeValue,
  collectUniqueApprovedRecords,
  createRecordVersionSnapshot,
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
  uniqueTrimmedStrings,
} from './../../utils/textNormalization.ts';
// Shared quota, IndexedDB transaction, multi-tab write-barrier and embedding-cache primitives.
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

export type KnowledgeSource = 'bundled' | 'custom' | 'learned' | 'pack';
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

interface MetadataEntry extends KnowledgeRecordInput {
  key: string;
  value?: unknown;
  updatedAt?: string;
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

interface GenerationCursorPage<TRecord, TCursor> {
  records: TRecord[];
  nextCursor: TCursor | null;
  hasMore: boolean;
  limit: number;
  generationId: string;
  pointerRevision?: number;
}

export interface KnowledgeSearchResult {
  record: GenerationKnowledgeRecord;
  score: number;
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

interface PostingSearchOptions {
  source?: string;
  approvedOnly?: boolean;
  limit?: number;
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

interface HybridSearchOptions extends CandidateSearchOptions, VectorSearchOptions {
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

interface SwitchGenerationOptions {
  timestamp: string;
  requiredState: GenerationManifestState;
  disallowCurrentTarget?: boolean;
  cutover?: { reason?: string } | null;
  extraMetadataPuts?: MetadataPut[];
  deleteMetadataKeys?: string[];
  rollback?: boolean;
  checkWriteBarrier?: boolean;
  abortMessage: string;
}

type ReviewResolution =
  | { status: 'stale' }
  | { status: 'accepted'; record: GenerationKnowledgeRecord };

interface PretrainedUsearchCacheEntry {
  index: UsearchVectorIndex;
  keyToRecord: Map<number, { id: string; source: string }>;
  generationId: string;
  indexed: number;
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

type IndexedDbTransactionWithBarrierError = IDBTransaction & {
  __legacyWriteBarrierError?: unknown;
  __generationError?: unknown;
};

export function idbRequestResult<T>(request: IDBRequest<T>, errorMessage = 'IndexedDB request failed.'): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error(errorMessage));
  });
}

export function idbTransactionResult(
  transaction: IndexedDbTransactionWithBarrierError,
  errorField: '__legacyWriteBarrierError' | '__generationError' = '__legacyWriteBarrierError',
  abortMessage = 'IndexedDB transaction aborted.',
  failMessage = 'IndexedDB transaction failed.',
): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction[errorField] || transaction.error || new Error(abortMessage));
    transaction.onerror = () => reject(transaction[errorField] || transaction.error || new Error(failMessage));
  });
}

function abortIdbTransactionSafely(transaction: IDBTransaction) {
  try {
    transaction.abort();
  } catch (error) {
    if ((error as { name?: unknown })?.name !== 'InvalidStateError') throw error;
  }
}

export function createUniqueId(prefix = '') {
  const random = globalThis.crypto?.randomUUID?.() ||
    `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  return prefix ? `${prefix}-${random}` : random;
}

export async function sha256Hex(
  input: string | ArrayBuffer | ArrayBufferView,
  unsupportedMessage = 'Trình duyệt không hỗ trợ Web Crypto API để xác minh checksum SHA-256.',
) {
  if (!globalThis.crypto?.subtle) {
    throw new Error(unsupportedMessage);
  }
  const data = (typeof input === 'string' ? new TextEncoder().encode(input) : input) as BufferSource;
  const digest = await globalThis.crypto.subtle.digest('SHA-256', data);
  return [...new Uint8Array(digest)]
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

function abortWithBarrierError(transaction: IndexedDbTransactionWithBarrierError, message: string) {
  transaction.__legacyWriteBarrierError = new Error(message);
  abortIdbTransactionSafely(transaction);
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

export async function assertWriteBarrierClear(
  database: IDBDatabase,
  metadataStore = 'metadata',
  message = 'Knowledge writes are paused for a generation migration.',
) {
  if (!database.objectStoreNames.contains(metadataStore)) return;
  const transaction = database.transaction(metadataStore, 'readonly');
  const done = idbTransactionResult(transaction);
  const entry = await idbRequestResult(
    transaction.objectStore(metadataStore).get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY),
  );
  await done;
  if (isWriteBarrierActive(entry?.value)) {
    throw new Error(message);
  }
}

export async function acquireLegacyKnowledgeWriteBarrier(
  database: IDBDatabase,
  { leaseMs = DEFAULT_BARRIER_LEASE_MS }: { leaseMs?: number } = {},
) {
  if (!Number.isInteger(leaseMs) || leaseMs < 30_000 || leaseMs > 60 * 60 * 1000) throw new RangeError('leaseMs must be between 30 seconds and one hour.');
  const ownerId = createUniqueId('write-barrier');
  const transaction = database.transaction('metadata', 'readwrite');
  const done = idbTransactionResult(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => abortWithBarrierError(transaction, 'Could not read the knowledge write barrier.');
  request.onsuccess = () => {
    const current = request.result?.value;
    if (isWriteBarrierActive(current)) {
      abortWithBarrierError(transaction, 'Another knowledge operation already holds the write barrier.');
      return;
    }
    const acquiredAt = Date.now();
    store.put({ key: LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, value: { ownerId, acquiredAt, renewedAt: acquiredAt, expiresAt: acquiredAt + leaseMs }, updatedAt: new Date(acquiredAt).toISOString() });
  };
  await done;
  return { ownerId, leaseMs };
}

export async function renewLegacyKnowledgeWriteBarrier(database: IDBDatabase, token: WriteBarrierToken) {
  if (!token?.ownerId || !Number.isInteger(token.leaseMs)) throw new TypeError('A valid write barrier token is required.');
  const transaction = database.transaction('metadata', 'readwrite');
  const done = idbTransactionResult(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => abortWithBarrierError(transaction, 'Could not renew the knowledge write barrier.');
  request.onsuccess = () => {
    const current = request.result?.value;
    if (!current || current.ownerId !== token.ownerId || current.expiresAt <= Date.now()) {
      abortWithBarrierError(transaction, 'Knowledge write barrier ownership was lost.');
      return;
    }
    const renewedAt = Date.now();
    store.put({ key: LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, value: { ...current, renewedAt, expiresAt: renewedAt + token.leaseMs }, updatedAt: new Date(renewedAt).toISOString() });
  };
  await done;
  return true;
}

export async function releaseLegacyKnowledgeWriteBarrier(database: IDBDatabase, token: WriteBarrierToken) {
  if (!token?.ownerId) return false;
  const transaction = database.transaction('metadata', 'readwrite');
  const done = idbTransactionResult(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => transaction.abort();
  request.onsuccess = () => { if (request.result?.value?.ownerId === token.ownerId) store.delete(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY); };
  await done;
  return true;
}

async function attachCachedPretrainedEmbeddings(
  records: GenerationKnowledgeRecord[],
  knownMetadata: PretrainedEmbeddingMetadata | null,
  getMetadataFn: () => Promise<PretrainedEmbeddingMetadata | null>,
  getEmbeddingInput: (record: GenerationKnowledgeRecord) => string,
) {
  try {
    if (!Array.isArray(records) || !records.length) return;
    const metadata = knownMetadata || await getMetadataFn?.();
    if (!metadata?.ready) return;
    const vectors = await embedTextsPretrained(records.map(getEmbeddingInput));
    if (!vectors) return;
    for (let index = 0; index < records.length; index += 1) {
      const vector = vectors[index];
      records[index].pretrainedEmbedding = quantizePretrainedEmbedding(vector);
      records[index].pretrainedVectorKeys = pretrainedEmbeddingKeys(vector);
      records[index].pretrainedEmbeddingVersion = PRETRAINED_EMBEDDING_VERSION;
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
) {
  const metadata = await getMetadataFn?.();
  if (!metadata?.ready || !Array.isArray(records) || !records.length) return;
  for (let offset = 0; offset < records.length; offset += batchSize) {
    await attachCachedPretrainedEmbeddings(
      records.slice(offset, offset + batchSize),
      metadata,
      getMetadataFn,
      getEmbeddingInput,
    );
  }
}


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
} from './../../engines/retrieval/embeddingEngine.ts';
import { UsearchVectorIndex } from '../../bindings/demiWasm.ts';

/**
 * Pure helpers and repositories for generation-scoped IndexedDB inverted stores.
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
 * `recordKey`; callers delete by IDBKeyRange.only(prefix) in the same
 * read-write transaction as canonical record replacement/deletion.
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


// Physical schema for the generation adapter. This is intentionally additive:
// callers must opt into it from a future versionchange migration. v13 runtime
// readers, writers, and restore transactions remain authoritative until parity
// and Chromium recovery tests pass.
export const pretrainedUsearchIndexCache = new Map<string, PretrainedUsearchCacheEntry>();

export const GENERATION_STORE_NAMES = Object.freeze({
  manifests: 'knowledgeGenerations',
  records: 'knowledgeByGeneration',
  tokens: 'knowledgeTokenLookup',
  aliases: 'knowledgeAliasLookup',
  vectors: 'knowledgeVectorLookup',
  pretrainedVectors: 'knowledgePretrainedVectorLookup',
  versions: 'knowledgeVersionsByGeneration',
  reviews: 'knowledgeReviewsByGeneration',
});

interface GenerationStoreDefinition {
  name: string;
  keyPath: string | string[];
  indexes: unknown[][];
}

const GENERATION_STORE_DEFINITIONS = Object.freeze<GenerationStoreDefinition[]>([
  {
    name: GENERATION_STORE_NAMES.manifests,
    keyPath: 'generationId',
    indexes: [
      ['state', 'state'],
      ['parentGenerationId', 'parentGenerationId'],
      ['createdAt', 'createdAt'],
    ],
  },
  {
    name: GENERATION_STORE_NAMES.records,
    keyPath: ['generationId', 'source', 'id'],
    indexes: [
      ['generationSource', ['generationId', 'source']],
      ['generationQuestionSource', ['generationId', 'normalizedQuestion', 'source']],
      ['generationCategorySource', ['generationId', 'categoryId', 'source']],
      ['generationPackSource', ['generationId', 'packId', 'source']],
      ['generationStatusSource', ['generationId', 'status', 'source']],
    ],
  },
  ...[
    GENERATION_STORE_NAMES.tokens,
    GENERATION_STORE_NAMES.aliases,
    GENERATION_STORE_NAMES.vectors,
    GENERATION_STORE_NAMES.pretrainedVectors,
  ].map((name) => ({
    name,
    keyPath: ['generationId', 'value', 'source', 'recordId'],
    indexes: [
      ['generationValue', ['generationId', 'value']],
      ['generationValueSource', ['generationId', 'value', 'source']],
      ['generationValueSourceRecord', ['generationId', 'value', 'source', 'recordId']],
      ['record', 'recordKey'],
    ],
  })),
  {
    name: GENERATION_STORE_NAMES.versions,
    keyPath: ['generationId', 'source', 'recordId', 'versionId'],
    indexes: [
      ['generationRecord', ['generationId', 'source', 'recordId']],
      ['generationSource', ['generationId', 'source']],
    ],
  },
  {
    name: GENERATION_STORE_NAMES.reviews,
    keyPath: ['generationId', 'proposalId'],
    indexes: [
      ['generationStatus', ['generationId', 'status']],
      ['generationSourceRecord', ['generationId', 'source', 'recordId']],
    ],
  },
]);

/**
 * Creates the physical stores and indexes for a future additive schema
 * migration. Must only be called from an IndexedDB versionchange transaction.
 * Existing stores are reused so a migration can safely resume after a version
 * bump that created only part of the planned schema.
 */
export function createGenerationStores({
  database,
  transaction,
}: { database?: IDBDatabase; transaction?: IDBTransaction | null } = {}) {
  if (!database || typeof database.createObjectStore !== 'function') {
    throw new TypeError('database must be an IndexedDB database.');
  }
  if (!transaction || typeof transaction.objectStore !== 'function') {
    throw new TypeError('transaction must be the active versionchange transaction.');
  }

  for (const definition of GENERATION_STORE_DEFINITIONS) {
    const store = database.objectStoreNames.contains(definition.name)
      ? transaction.objectStore(definition.name)
      : database.createObjectStore(definition.name, { keyPath: definition.keyPath });

    if (JSON.stringify(store.keyPath) !== JSON.stringify(definition.keyPath)) {
      throw new Error(`Generation store "${definition.name}" has an incompatible keyPath.`);
    }

    for (const indexEntry of definition.indexes) {
      const [indexName, keyPath] = indexEntry as [string, string | string[]];
      if (!store.indexNames.contains(indexName)) {
        store.createIndex(indexName, keyPath, { unique: false });
      } else {
        const existingIndex = store.index(indexName);
        if (JSON.stringify(existingIndex.keyPath) !== JSON.stringify(keyPath) ||
          existingIndex.unique || existingIndex.multiEntry) {
          throw new Error(`Generation index "${definition.name}.${indexName}" is incompatible.`);
        }
      }
    }
  }

  return Object.values(GENERATION_STORE_NAMES);
}


function generationTransactionResult(transaction: IDBTransaction) {
  return idbTransactionResult(
    transaction,
    '__generationError',
    'Generation IndexedDB transaction aborted.',
    'Generation IndexedDB transaction failed.',
  );
}

function abortGenerationTransaction(
  transaction: IndexedDbTransactionWithBarrierError,
  message: string,
  code: string | null = null,
) {
  if (!transaction.__generationError) {
    const error = new Error(message) as Error & { code?: string };
    if (code) error.code = code;
    transaction.__generationError = error;
  }
  abortIdbTransactionSafely(transaction);
}

function generationRequestResult<T>(request: IDBRequest<T>) {
  return idbRequestResult(request, 'Generation IndexedDB request failed.');
}

const GENERATION_CHECKSUM_BATCH_SIZE = 500;

const GENERATION_POSTING_STORES = Object.freeze(
  Object.values(GENERATION_INDEX_STORES)
);

const GENERATION_DATA_STORES = Object.freeze([
  GENERATION_STORE_NAMES.records,
  ...GENERATION_POSTING_STORES,
  GENERATION_STORE_NAMES.versions,
  GENERATION_STORE_NAMES.reviews,
]);

async function calculateGenerationSnapshotChecksum(
  database: IDBDatabase,
  generationId: string,
  { onBatch }: { onBatch?: () => void | Promise<void> } = {},
) {
  const batchSize = GENERATION_CHECKSUM_BATCH_SIZE;
  const stores = GENERATION_DATA_STORES;
  let chain = '0'.repeat(64);

  for (const storeName of stores) {
    let afterKey: IDBValidKey | null = null;
    let pageIndex = 0;
    const upperKey = storeName === GENERATION_STORE_NAMES.records
      ? [generationId, '\uffff', '\uffff']
      : (storeName === GENERATION_STORE_NAMES.reviews
        ? [generationId, '\uffff']
        : [generationId, '\uffff', '\uffff', '\uffff']);

    while (true) {
      await onBatch?.();
      const transaction = database.transaction(storeName, 'readonly');
      const completed = generationTransactionResult(transaction);
      const store = transaction.objectStore(storeName);
      const range: IDBKeyRange = afterKey === null
        ? generationStoreRange(storeName, generationId)
        : IDBKeyRange.bound(afterKey, upperKey, true, false);
      const [rows, keys] = await Promise.all([
        generationRequestResult(store.getAll(range, batchSize)),
        generationRequestResult(store.getAllKeys(range, batchSize)),
      ]);
      await completed;
      if (!rows.length) break;

      const payload = JSON.stringify(rows.map(canonicalizeValue));
      chain = await sha256Hex(
        `${chain}:${storeName}:${pageIndex}:${rows.length}:${payload}`,
        'Web Crypto API is required to verify a generation checksum.',
      );
      afterKey = keys.at(-1) ?? null;
      pageIndex += 1;
      if (rows.length < batchSize) break;
    }
  }

  return chain;
}


/**
 * A generation becomes an immutable snapshot once its checksum and counts are
 * marked ready. Live production writes must opt into allowActiveWrites and pass
 * an explicit pointer/state check in the same IndexedDB transaction so late
 * mutations cannot race activation or mutate retained/validating snapshots.
 */
function guardGenerationWritable(
  transaction: IDBTransaction,
  generationId: string,
  {
    allowActiveWrites = false,
    expectedPointerRevision = null,
    metadataStore = 'metadata',
  }: {
    allowActiveWrites?: boolean;
    expectedPointerRevision?: number | null;
    metadataStore?: string;
  } = {},
) {
  const request = transaction.objectStore(GENERATION_STORE_NAMES.manifests).get(generationId);
  request.onerror = () => abortGenerationTransaction(transaction, 'Failed to verify generation manifest.');
  request.onsuccess = () => {
    const manifest = request.result;
    if (!manifest) {
      if (allowActiveWrites) {
        abortGenerationTransaction(transaction, `Generation "${generationId}" manifest is missing.`);
      }
      return;
    }
    if (manifest.state === 'building') return;
    if (!allowActiveWrites || manifest.state !== 'active') {
      abortGenerationTransaction(transaction, `Generation "${generationId}" is immutable in state "${manifest.state}".`);
      return;
    }
    if (!transaction.objectStoreNames.contains(metadataStore)) {
      abortGenerationTransaction(transaction, `Metadata store "${metadataStore}" is required for active generation writes.`);
      return;
    }
    const meta = transaction.objectStore(metadataStore);
    const barrierRequest = meta.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
    barrierRequest.onerror = () => abortGenerationTransaction(transaction, 'Could not verify the knowledge write barrier.');
    barrierRequest.onsuccess = () => {
      if (isWriteBarrierActive(barrierRequest.result?.value)) {
        abortGenerationTransaction(transaction, 'Knowledge writes are paused for a generation migration.');
        return;
      }
      const pointerRequest = meta.get(GENERATION_ACTIVE_POINTER_KEY);
      pointerRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to verify active generation pointer.');
      pointerRequest.onsuccess = () => {
        const pointer = pointerRequest.result;
        if (!pointer || pointer.generationId !== generationId) {
          abortGenerationTransaction(
            transaction,
            `Active generation pointer changed away from "${generationId}".`,
            'GENERATION_CHANGED',
          );
          return;
        }
        if (expectedPointerRevision != null && pointer.revision !== expectedPointerRevision) {
          abortGenerationTransaction(
            transaction,
            `Active generation pointer revision changed (expected ${expectedPointerRevision}, got ${pointer.revision}).`,
            'GENERATION_CHANGED',
          );
          return;
        }
        if (!manifest.liveMutated) {
          transaction.objectStore(GENERATION_STORE_NAMES.manifests).put({
            ...manifest,
            liveMutated: true,
            updatedAt: new Date().toISOString(),
          });
        }
      };
    };
  };
}

function guardGenerationReadSnapshot(
  transaction: IDBTransaction,
  {
    metadataStore = 'metadata',
    generationId,
    expectedPointerRevision = null,
  }: {
    metadataStore?: string;
    generationId: string;
    expectedPointerRevision?: number | null;
  },
) {
  if (expectedPointerRevision == null || !transaction.objectStoreNames.contains(metadataStore)) {
    return;
  }
  const pointerRequest = transaction.objectStore(metadataStore).get(GENERATION_ACTIVE_POINTER_KEY);
  pointerRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to verify pinned generation snapshot.');
  pointerRequest.onsuccess = () => {
    const pointer = pointerRequest.result;
    if (!pointer || pointer.generationId !== generationId || pointer.revision !== expectedPointerRevision) {
      abortGenerationTransaction(
        transaction,
        `Generation "${generationId}" snapshot changed during multi-page read.`,
        'GENERATION_CHANGED',
      );
    }
  };
}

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

function queueGenerationVersionChange(
  versionsStore: IDBObjectStore,
  existingVersions: GenerationVersionRecord[],
  current: GenerationKnowledgeRecord | null,
  next: GenerationKnowledgeRecord | null,
  source: string,
  generationId: string,
) {
  const now = new Date().toISOString();
  const currentSnapshot = current ? generationRecordSnapshot(current) : null;
  const nextSnapshot = next ? generationRecordSnapshot(next) : null;
  const currentSignature = currentSnapshot === null ? null : JSON.stringify(currentSnapshot);
  const nextSignature = nextSnapshot === null ? null : JSON.stringify(nextSnapshot);
  let baseVersion = currentSignature === null
    ? null
    : existingVersions.find((version) =>
      JSON.stringify(generationRecordSnapshot(version.content)) === currentSignature
    );

  if (current && !baseVersion) {
    baseVersion = {
      generationId,
      source,
      recordId: current.id,
      versionId: createUniqueId(),
      content: currentSnapshot as GenerationKnowledgeRecord,
      createdAt: typeof current.createdAt === 'string'
        ? current.createdAt
        : (typeof current.updatedAt === 'string' ? current.updatedAt : now),
      recordedAt: getNextMonotonicVersionTimestamp(existingVersions, now),
      status: 'superseded',
    };
    versionsStore.add(baseVersion);
    existingVersions.push(baseVersion);
  }

  if (currentSignature === nextSignature) return;
  for (const version of existingVersions) {
    if (version.status === 'active') {
      versionsStore.put({ ...version, status: 'superseded' });
    }
  }

  if (next) {
    versionsStore.add({
      generationId,
      source,
      recordId: next.id,
      versionId: createUniqueId(),
      content: nextSnapshot,
      createdAt: typeof next.createdAt === 'string'
        ? next.createdAt
        : (typeof next.updatedAt === 'string' ? next.updatedAt : now),
      recordedAt: getNextMonotonicVersionTimestamp(existingVersions, now),
      status: 'active',
      ...(baseVersion?.versionId ? { basedOnVersionId: baseVersion.versionId } : {}),
    });
  }
}

export const GENERATION_ACTIVE_POINTER_KEY = 'knowledge:active-generation';

function generationStoreRange(storeName: string, generationId: string): IDBKeyRange {
  switch (storeName) {
    case GENERATION_STORE_NAMES.records:
      return IDBKeyRange.bound([generationId, '', ''], [generationId, '\uffff', '\uffff']);
    case GENERATION_STORE_NAMES.tokens:
    case GENERATION_STORE_NAMES.aliases:
    case GENERATION_STORE_NAMES.vectors:
    case GENERATION_STORE_NAMES.pretrainedVectors:
      return IDBKeyRange.bound([generationId, '', '', ''], [generationId, '\uffff', '\uffff', '\uffff']);
    case GENERATION_STORE_NAMES.versions:
      return IDBKeyRange.bound([generationId, '', '', ''], [generationId, '\uffff', '\uffff', '\uffff']);
    case GENERATION_STORE_NAMES.reviews:
      return IDBKeyRange.bound([generationId, ''], [generationId, '\uffff']);
    default:
      throw new Error('Unknown generation store: ' + storeName);
  }
}

/**
 * Atomic lifecycle operations for generation manifests and the active pointer.
 * Record contents are managed by GenerationKnowledgeRepository; this manager
 * never deletes an active generation and only activates verified manifests.
 */
export class GenerationLifecycleManager {
  database: IDBDatabase;
  metadataStore: string;
  batchSize: number;

  constructor(
    database: IDBDatabase,
    { metadataStore = 'metadata', batchSize = 500 }: { metadataStore?: string; batchSize?: number } = {},
  ) {
    if (!database || typeof database.transaction !== 'function') {
      throw new TypeError('database must be an open IndexedDB database.');
    }
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
      throw new RangeError('batchSize must be between 1 and 1000.');
    }
    this.database = database;
    this.metadataStore = metadataStore;
    this.batchSize = batchSize;
  }

  async getActiveGenerationId() {
    const transaction = this.database.transaction(this.metadataStore, 'readonly');
    const completed = generationTransactionResult(transaction);
    const pointer = await generationRequestResult(
      transaction.objectStore(this.metadataStore).get(GENERATION_ACTIVE_POINTER_KEY)
    );
    await completed;
    return pointer?.generationId || null;
  }

  async getManifest(generationId: string): Promise<GenerationManifest | null> {
    requireNonEmptyString(generationId, 'generationId');
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.manifests, 'readonly');
    const completed = generationTransactionResult(transaction);
    const manifest = await generationRequestResult(
      transaction.objectStore(GENERATION_STORE_NAMES.manifests).get(generationId)
    ) as GenerationManifest | undefined;
    await completed;
    return manifest || null;
  }

  /** @param {{ generationId: string, parentGenerationId?: string | null, reason?: string, createdAt?: string }} options */
  async createGeneration({
    generationId,
    parentGenerationId = null,
    reason = 'migration',
    createdAt = new Date().toISOString(),
  }: {
    generationId: string;
    parentGenerationId?: string | null;
    reason?: string;
    createdAt?: string;
  }) {
    requireNonEmptyString(generationId, 'generationId');
    requireNonEmptyString(reason, 'reason');
    if (parentGenerationId !== null) requireNonEmptyString(parentGenerationId, 'parentGenerationId');
    if (!Number.isFinite(Date.parse(createdAt))) throw new TypeError('createdAt must be a valid date string.');
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.manifests, 'readwrite');
    const completed = generationTransactionResult(transaction);
    const manifest: GenerationManifest = {
      generationId,
      parentGenerationId,
      state: 'building',
      reason,
      schemaVersion: 14,
      createdAt,
      updatedAt: createdAt,
      recordCount: 0,
      versionCount: 0,
      reviewCount: 0,
      sourceCounts: {},
    };
    transaction.objectStore(GENERATION_STORE_NAMES.manifests).add(manifest);
    await completed;
    return manifest;
  }

  /**
   * Calculate a stable SHA-256 checksum over a generation's canonical records,
   * inverted indexes, versions, and review proposals using a fixed page size.
   * The fixed page size makes the checksum independent of caller configuration.
   *
   * @param {string} generationId
   */
  async calculateGenerationChecksum(generationId: string) {
    requireNonEmptyString(generationId, 'generationId');
    const manifest = await this.getManifest(generationId);
    if (!manifest) throw new Error('Cannot checksum a generation without a manifest.');
    return calculateGenerationSnapshotChecksum(this.database, generationId);
  }

  /**
   * Freeze a building generation, hash its canonical records and all derived
   * postings/history in bounded pages, then mark the exact frozen snapshot ready.
   * A crash leaves state=validating, which is immutable and can be revalidated
   * by calling this method again.
   *
   * @param {string} generationId
   * @param {{ expectedRecordCount: number, expectedVersionCount: number, expectedReviewCount: number, sourceCounts?: Record<string, number>, checksum?: string, validatedAt?: string }} validation
   */
  async markGenerationReady(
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
      expectedRecordCount?: number;
      expectedVersionCount?: number;
      expectedReviewCount?: number;
      sourceCounts?: Record<string, number>;
      checksum?: string;
      validatedAt?: string;
      beforeChecksumBatch?: () => void | Promise<void>;
    },
  ) {
    requireNonEmptyString(generationId, 'generationId');
    for (const [name, value] of Object.entries({
      expectedRecordCount, expectedVersionCount, expectedReviewCount,
    })) {
      if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
        throw new RangeError(name + ' must be a non-negative integer.');
      }
    }
    if (checksum !== undefined && (typeof checksum !== 'string' || !/^[a-f0-9]{64}$/i.test(checksum))) {
      throw new TypeError('checksum must be a SHA-256 hex digest when provided.');
    }
    const validatedAtValue = validatedAt ?? new Date().toISOString();
    if (!Number.isFinite(Date.parse(validatedAtValue))) {
      throw new TypeError('validatedAt must be a valid date string.');
    }

    // Persist the validation fence before reading the snapshot. All managed
    // repository mutations abort unless the manifest remains in "building".
    const freeze = this.database.transaction(GENERATION_STORE_NAMES.manifests, 'readwrite');
    const freezeDone = generationTransactionResult(freeze);
    const freezeStore = freeze.objectStore(GENERATION_STORE_NAMES.manifests);
    let frozen = false;
    const freezeRequest = freezeStore.get(generationId);
    freezeRequest.onerror = () => freeze.abort();
    freezeRequest.onsuccess = () => {
      const manifest = freezeRequest.result;
      if (!manifest || !['building', 'validating'].includes(manifest.state)) {
        freeze.abort();
        return;
      }
      if (manifest.state === 'building') {
        freezeStore.put({ ...manifest, state: 'validating', updatedAt: validatedAtValue });
      }
      frozen = true;
    };
    await freezeDone;
    if (!frozen) throw new Error('Generation cannot enter validation from its current state.');

    const actualChecksum = await calculateGenerationSnapshotChecksum(
      this.database,
      generationId,
      { onBatch: beforeChecksumBatch },
    );
    await beforeChecksumBatch?.();
    if (checksum !== undefined && checksum.toLowerCase() !== actualChecksum) {
      throw new Error('Generation checksum mismatch; the frozen snapshot was not marked ready.');
    }

    const storeNames = [
      GENERATION_STORE_NAMES.manifests,
      GENERATION_STORE_NAMES.records,
      GENERATION_STORE_NAMES.versions,
      GENERATION_STORE_NAMES.reviews,
    ];
    const transaction = this.database.transaction(storeNames, 'readwrite');
    const completed = generationTransactionResult(transaction);
    const manifestStore = transaction.objectStore(GENERATION_STORE_NAMES.manifests);
    const manifestRequest = manifestStore.get(generationId);
    let readyManifest: GenerationManifest | undefined;

    manifestRequest.onerror = () => transaction.abort();
    manifestRequest.onsuccess = () => {
      const manifest = manifestRequest.result;
      if (!manifest || manifest.state !== 'validating') {
        transaction.abort();
        return;
      }
      const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
      const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
      const reviewsStore = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
      const sources = KNOWLEDGE_SOURCES;
      Promise.all([
        ...sources.map((source) => generationRequestResult(
          recordsStore.index('generationSource').count([generationId, source])
        )),
        ...sources.map((source) => generationRequestResult(
          versionsStore.index('generationSource').count([generationId, source])
        )),
        generationRequestResult(reviewsStore.index('generationStatus').count(
          IDBKeyRange.bound([generationId, ''], [generationId, '\uffff'])
        )),
      ]).then((counts) => {
        const actualSourceCounts = Object.fromEntries(
          sources.map((source, index) => [source, counts[index]])
        );
        const actualRecordCount = Object.values(actualSourceCounts)
          .reduce((sum, value) => sum + value, 0);
        const actualVersionCount = counts.slice(sources.length, sources.length * 2)
          .reduce((sum, value) => sum + value, 0);
        const actualReviewCount = counts.at(-1);
        const sourceCountsMatch = Object.entries(sourceCounts).every(([source, count]) =>
          actualSourceCounts[source] === count
        );
        if (actualRecordCount !== expectedRecordCount ||
          actualVersionCount !== expectedVersionCount ||
          actualReviewCount !== expectedReviewCount ||
          !sourceCountsMatch) {
          transaction.abort();
          return;
        }
        readyManifest = {
          ...manifest,
          state: 'ready',
          recordCount: actualRecordCount,
          versionCount: actualVersionCount,
          reviewCount: actualReviewCount,
          sourceCounts: actualSourceCounts,
          checksum: actualChecksum,
          validatedAt: validatedAtValue,
          updatedAt: validatedAtValue,
        };
        manifestStore.put(readyManifest);
      }).catch(() => transaction.abort());
    };

    await completed;
    if (!readyManifest) {
      throw new Error('Generation validation failed; counts or source totals did not match.');
    }
    return readyManifest;
  }

  async _switchActiveGeneration(generationId: string, {
    timestamp,
    requiredState,
    disallowCurrentTarget = false,
    cutover = null,
    extraMetadataPuts = [],
    deleteMetadataKeys = [],
    rollback = false,
    checkWriteBarrier = false,
    abortMessage,
  }: SwitchGenerationOptions): Promise<ActiveGenerationPointer> {
    requireNonEmptyString(generationId, 'generationId');
    if (!Number.isFinite(Date.parse(timestamp))) {
      throw new TypeError(`${rollback ? 'rolledBackAt' : 'activatedAt'} must be a valid date string.`);
    }
    const transaction = this.database.transaction(
      [this.metadataStore, GENERATION_STORE_NAMES.manifests],
      'readwrite'
    );
    const completed = generationTransactionResult(transaction);
    const metadata = transaction.objectStore(this.metadataStore);
    const manifests = transaction.objectStore(GENERATION_STORE_NAMES.manifests);
    let pointer: ActiveGenerationPointer | null = null;
    let nextCutover: {
      mode: string;
      activeGenerationId: string;
      reason?: string;
      updatedAt: string;
    } | null = null;
    const currentRequest = metadata.get(GENERATION_ACTIVE_POINTER_KEY);
    const targetRequest = manifests.get(generationId);
    const barrierRequest = checkWriteBarrier ? metadata.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY) : null;
    Promise.all([
      generationRequestResult(currentRequest),
      generationRequestResult(targetRequest),
      barrierRequest ? generationRequestResult(barrierRequest) : Promise.resolve(null),
    ])
      .then(([current, target, barrierEntry]) => {
        if (checkWriteBarrier && isWriteBarrierActive(barrierEntry?.value)) {
          abortGenerationTransaction(transaction, 'Knowledge writes are paused for a generation migration.');
          return;
        }
        if (!target || target.state !== requiredState ||
          (disallowCurrentTarget && current?.generationId === generationId)) {
          transaction.abort();
          return;
        }
        const revision = Number(current?.revision || 0) + 1;
        if (current?.generationId && current.generationId !== generationId) {
          const previousRequest = manifests.get(current.generationId);
          previousRequest.onsuccess = () => {
            if (previousRequest.result) {
              manifests.put({ ...previousRequest.result, state: 'retained', retainedAt: timestamp, updatedAt: timestamp });
            }
          };
        }
        manifests.put({ ...target, state: 'active', activatedAt: timestamp, updatedAt: timestamp });
        pointer = { key: GENERATION_ACTIVE_POINTER_KEY, generationId, revision, updatedAt: timestamp };
        metadata.put(pointer);
        if (cutover && typeof cutover === 'object') {
          nextCutover = {
            mode: 'generation',
            activeGenerationId: generationId,
            ...(cutover.reason ? { reason: cutover.reason } : {}),
            updatedAt: timestamp,
          };
          metadata.put({
            key: GENERATION_CUTOVER_KEY,
            value: nextCutover,
            updatedAt: timestamp,
          });
        }
        for (const item of extraMetadataPuts) {
          if (item && typeof item.key === 'string' && item.key) {
            metadata.put({
              key: item.key,
              value: item.value,
              updatedAt: timestamp,
            });
          }
        }
        for (const key of deleteMetadataKeys) {
          if (typeof key === 'string' && key) {
            metadata.delete(key);
          }
        }
      })
      .catch(() => transaction.abort());
    await completed;
    if (!pointer) throw new Error(abortMessage);
    if (typeof BroadcastChannel !== 'undefined') {
      const channel = new BroadcastChannel('demi-generation');
      channel.postMessage({
        type: 'active-generation-changed',
        ...(pointer as ActiveGenerationPointer),
        ...(rollback ? { rollback: true } : {}),
      });
      if (nextCutover) {
        channel.postMessage({
          type: 'generation-cutover-changed',
          ...(nextCutover as {
            mode: string;
            activeGenerationId: string;
            reason?: string;
            updatedAt: string;
          }),
        });
      }
      channel.close();
    }
    return pointer;
  }

  /** @param {{ activatedAt?: string, cutover?: { reason?: string } | null, extraMetadataPuts?: Array<{ key: string, value: unknown }>, deleteMetadataKeys?: string[], checkWriteBarrier?: boolean }} [options] */
  async activateGeneration(generationId: string, {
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
  } = {}) {
    return this._switchActiveGeneration(generationId, {
      timestamp: activatedAt,
      requiredState: 'ready',
      cutover,
      extraMetadataPuts,
      deleteMetadataKeys,
      checkWriteBarrier,
      abortMessage: 'Generation activation was aborted.',
    });
  }

  /** @param {{ rolledBackAt?: string, cutover?: { reason?: string } | null }} [options] */
  async rollbackGeneration(generationId: string, {
    rolledBackAt = new Date().toISOString(),
    cutover = null,
  }: {
    rolledBackAt?: string;
    cutover?: { reason?: string } | null;
  } = {}) {
    return this._switchActiveGeneration(generationId, {
      timestamp: rolledBackAt,
      requiredState: 'retained',
      disallowCurrentTarget: true,
      cutover,
      rollback: true,
      abortMessage: 'Generation rollback was aborted.',
    });
  }

  async getPointer(): Promise<ActiveGenerationPointer | null> {
    if (!this.database.objectStoreNames.contains(this.metadataStore)) return null;
    const transaction = this.database.transaction(this.metadataStore, 'readonly');
    const completed = generationTransactionResult(transaction);
    const pointer = await generationRequestResult(
      transaction.objectStore(this.metadataStore).get(GENERATION_ACTIVE_POINTER_KEY)
    ) as ActiveGenerationPointer | undefined;
    await completed;
    return pointer || null;
  }

  async listGenerations(): Promise<GenerationManifest[]> {
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.manifests, 'readonly');
    const completed = generationTransactionResult(transaction);
    const manifests = await generationRequestResult(
      transaction.objectStore(GENERATION_STORE_NAMES.manifests).getAll()
    ) as GenerationManifest[];
    await completed;
    return manifests.sort((left, right) =>
      String(left.createdAt || '').localeCompare(String(right.createdAt || ''))
    );
  }

  async verifyGenerationIntegrity(generationId: string, { verifyChecksum = true }: { verifyChecksum?: boolean } = {}) {
    requireNonEmptyString(generationId, 'generationId');
    const manifest = await this.getManifest(generationId);
    if (!manifest) {
      return { ok: false, generationId, reason: 'missing_manifest' };
    }
    if (!['ready', 'active', 'retained', 'building', 'validating'].includes(manifest.state)) {
      return { ok: false, generationId, state: manifest.state, reason: 'invalid_state' };
    }
    if (manifest.state === 'active') {
      const pointer = await this.getPointer();
      if (!pointer || pointer.generationId !== generationId) {
        return { ok: false, generationId, state: manifest.state, reason: 'pointer_mismatch' };
      }
    }
    const sources = KNOWLEDGE_SOURCES;
    const transaction = this.database.transaction([
      GENERATION_STORE_NAMES.records,
      GENERATION_STORE_NAMES.versions,
      GENERATION_STORE_NAMES.reviews,
    ], 'readonly');
    const done = generationTransactionResult(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    const reviewsStore = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
    const counts: number[] = await Promise.all([
      ...sources.map((source) => generationRequestResult(
        recordsStore.index('generationSource').count([generationId, source])
      )),
      ...sources.map((source) => generationRequestResult(
        versionsStore.index('generationSource').count([generationId, source])
      )),
      generationRequestResult(reviewsStore.index('generationStatus').count(
        IDBKeyRange.bound([generationId, ''], [generationId, '\uffff'])
      )),
    ]);
    await done;
    const actualSourceCounts = Object.fromEntries(
      sources.map((source, index) => [source, counts[index]])
    );
    const actualRecordCount = Object.values(actualSourceCounts).reduce((a, b) => a + b, 0);
    const actualVersionCount = counts.slice(sources.length, sources.length * 2).reduce((a, b) => a + b, 0);
    const actualReviewCount = counts.at(-1);
    const enforceCounts = ['ready', 'active', 'retained'].includes(manifest.state) && !manifest.liveMutated;
    if (enforceCounts && (
      actualRecordCount !== manifest.recordCount ||
      actualVersionCount !== manifest.versionCount ||
      actualReviewCount !== manifest.reviewCount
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
        actual: {
          recordCount: actualRecordCount,
          versionCount: actualVersionCount,
          reviewCount: actualReviewCount,
          sourceCounts: actualSourceCounts,
        },
      };
    }

    let actualChecksum = manifest.checksum || null;
    if (verifyChecksum && manifest.checksum && enforceCounts) {
      actualChecksum = await calculateGenerationSnapshotChecksum(this.database, generationId);
      if (actualChecksum !== manifest.checksum) {
        return {
          ok: false,
          generationId,
          state: manifest.state,
          reason: 'checksum_mismatch',
          expectedChecksum: manifest.checksum,
          actualChecksum,
        };
      }
    }
    return {
      ok: true,
      generationId,
      state: manifest.state,
      liveMutated: Boolean(manifest.liveMutated),
      recordCount: actualRecordCount,
      versionCount: actualVersionCount,
      reviewCount: actualReviewCount,
      sourceCounts: actualSourceCounts,
      checksum: actualChecksum,
    };
  }

  async cleanupOldGenerations({ retainCount = 1 }: { retainCount?: number } = {}) {
    if (!Number.isInteger(retainCount) || retainCount < 0 || retainCount > 10) {
      throw new RangeError('retainCount must be an integer between 0 and 10.');
    }
    const [pointer, manifests] = await Promise.all([
      this.getPointer(),
      this.listGenerations(),
    ]);
    const activeId = pointer?.generationId || null;

    // Never delete active, in-progress building/validating, or newest retained generations.
    const deleting = manifests.filter((manifest) => manifest.state === 'deleting' && manifest.generationId !== activeId);
    const retained = manifests
      .filter((manifest) => ['retained', 'ready'].includes(manifest.state) && manifest.generationId !== activeId)
      .sort((left, right) =>
        String(right.retainedAt || right.activatedAt || right.createdAt || '').localeCompare(
          String(left.retainedAt || left.activatedAt || left.createdAt || '')
        )
      );
    const toDelete = [...deleting, ...retained.slice(retainCount)];
    const deleted = [];
    for (const manifest of toDelete) {
      if (this.database.objectStoreNames.contains(this.metadataStore)) {
        const markerTx = this.database.transaction(this.metadataStore, 'readwrite');
        const markerDone = generationTransactionResult(markerTx);
        markerTx.objectStore(this.metadataStore).put({
          key: `${GENERATION_CLEANUP_PREFIX}${manifest.generationId}`,
          value: { generationId: manifest.generationId, state: 'cleanup', startedAt: new Date().toISOString() },
          updatedAt: new Date().toISOString(),
        });
        await markerDone;
      }
      const removed = await this.deleteGeneration(manifest.generationId);
      if (removed) deleted.push(manifest.generationId);
    }
    return { deleted, retainedCount: Math.min(retainCount, retained.length) };
  }

  async deleteGeneration(generationId: string) {
    requireNonEmptyString(generationId, 'generationId');
    const hasMetadataStore = this.database.objectStoreNames.contains(this.metadataStore);
    const transaction = this.database.transaction(
      hasMetadataStore
        ? [this.metadataStore, GENERATION_STORE_NAMES.manifests]
        : [GENERATION_STORE_NAMES.manifests],
      'readwrite'
    );
    const completed = generationTransactionResult(transaction);
    const metadata = hasMetadataStore ? transaction.objectStore(this.metadataStore) : null;
    const manifests = transaction.objectStore(GENERATION_STORE_NAMES.manifests);
    const [pointer, manifest] = await Promise.all([
      metadata ? generationRequestResult(metadata.get(GENERATION_ACTIVE_POINTER_KEY)) : Promise.resolve(null),
      generationRequestResult(manifests.get(generationId)),
    ]);
    if (pointer?.generationId === generationId) {
      transaction.abort();
      await completed.catch(() => {});
      throw new Error('Cannot delete the active generation.');
    }
    if (!manifest) {
      transaction.abort();
      await completed.catch(() => {});
      return false;
    }
    manifests.put({ ...manifest, state: 'deleting', updatedAt: new Date().toISOString() });
    await completed;

    for (const storeName of GENERATION_DATA_STORES) {
      while (true) {
        const batch = this.database.transaction(storeName, 'readwrite');
        const done = generationTransactionResult(batch);
        const store = batch.objectStore(storeName);
        const range = generationStoreRange(storeName, generationId);
        const keys = await generationRequestResult(store.getAllKeys(range, this.batchSize));
        for (const key of keys) store.delete(key);
        await done;
        if (keys.length < this.batchSize) break;
      }
    }
    const removeManifest = this.database.transaction(
      this.database.objectStoreNames.contains(this.metadataStore)
        ? [GENERATION_STORE_NAMES.manifests, this.metadataStore]
        : [GENERATION_STORE_NAMES.manifests],
      'readwrite',
    );
    const removeDone = generationTransactionResult(removeManifest);
    removeManifest.objectStore(GENERATION_STORE_NAMES.manifests).delete(generationId);
    if (this.database.objectStoreNames.contains(this.metadataStore)) {
      removeManifest.objectStore(this.metadataStore).delete(`${GENERATION_CLEANUP_PREFIX}${generationId}`);
    }
    await removeDone;
    return true;
  }
}

/**
 * Explicit-snapshot & active-generation repository for the generation-scoped stores.
 * Enforces immutability of validating/ready/retained snapshots by default while
 * allowing authorized live coordinator writes when `allowActiveWrites` is true
 * and the active generation pointer matches inside the same IDB transaction.
 */
export class GenerationKnowledgeRepository {
  database: IDBDatabase;
  generationId: string;
  metadataStore: string;
  allowActiveWrites: boolean;
  expectedPointerRevision: number | null;

  constructor(
    database: IDBDatabase,
    generationId: string,
    {
      metadataStore = 'metadata',
      allowActiveWrites = false,
      expectedPointerRevision = null,
    }: {
      metadataStore?: string;
      allowActiveWrites?: boolean;
      expectedPointerRevision?: number | null;
    } = {},
  ) {
    if (!database || typeof database.transaction !== 'function') {
      throw new TypeError('database must be an open IndexedDB database.');
    }
    this.database = database;
    this.generationId = requireNonEmptyString(generationId, 'generationId');
    this.metadataStore = requireNonEmptyString(metadataStore, 'metadataStore');
    this.allowActiveWrites = Boolean(allowActiveWrites);
    this.expectedPointerRevision = expectedPointerRevision ?? null;
  }

  _hasMetadataStore() {
    return Boolean(this.database.objectStoreNames?.contains?.(this.metadataStore));
  }

  _writeStores(baseStores: string[]) {
    const stores = [...baseStores, GENERATION_STORE_NAMES.manifests];
    if (this.allowActiveWrites && this._hasMetadataStore()) {
      stores.push(this.metadataStore);
    }
    return [...new Set(stores)];
  }

  _readStores(baseStores: string[]) {
    const stores = [...baseStores];
    if (this.expectedPointerRevision != null && this._hasMetadataStore()) {
      stores.push(this.metadataStore);
    }
    return [...new Set(stores)];
  }

  _guardWrite(transaction: IDBTransaction) {
    guardGenerationWritable(transaction, this.generationId, {
      allowActiveWrites: this.allowActiveWrites,
      expectedPointerRevision: this.expectedPointerRevision,
      metadataStore: this.metadataStore,
    });
  }

  async _assertWriteBarrierClear() {
    if (!this.allowActiveWrites) return;
    return assertWriteBarrierClear(this.database, this.metadataStore);
  }

  _guardRead(transaction: IDBTransaction) {
    guardGenerationReadSnapshot(transaction, {
      metadataStore: this.metadataStore,
      generationId: this.generationId,
      expectedPointerRevision: this.expectedPointerRevision,
    });
  }

  normalizeKnowledgeRecord(record: KnowledgeRecordInput, source: KnowledgeSource | string = 'pack') {
    return normalizeGenerationRecord(record, source);
  }

  async getKnowledgeMetadata(key: string): Promise<unknown> {
    requireNonEmptyString(key, 'metadata key');
    if (!this._hasMetadataStore()) return undefined;
    const transaction = this.database.transaction(this.metadataStore, 'readonly');
    const completed = generationTransactionResult(transaction);
    const entry = await generationRequestResult(
      transaction.objectStore(this.metadataStore).get(key)
    ) as MetadataEntry | undefined;
    await completed;
    return entry?.value;
  }

  async setKnowledgeMetadata(key: string, value: unknown) {
    requireNonEmptyString(key, 'metadata key');
    if (isReservedKnowledgeMetadataKey(key)) {
      throw new Error(`Metadata key "${key}" is reserved for database lifecycle management.`);
    }
    const transaction = this.database.transaction(this.metadataStore, 'readwrite');
    const completed = generationTransactionResult(transaction);
    transaction.objectStore(this.metadataStore).put({
      key,
      value,
      updatedAt: new Date().toISOString(),
    });
    await completed;
    return true;
  }

  async _getPretrainedMetadata(): Promise<PretrainedEmbeddingMetadata | null> {
    return this.getKnowledgeMetadata('pretrained-embedding-v1')
      .catch(() => null) as Promise<PretrainedEmbeddingMetadata | null>;
  }

  async _addCachedPretrainedEmbeddings(
    records: GenerationKnowledgeRecord[],
    knownMetadata: PretrainedEmbeddingMetadata | null = null,
  ) {
    return attachCachedPretrainedEmbeddings(
      records,
      knownMetadata,
      () => this._getPretrainedMetadata(),
      getRecordEmbeddingInput,
    );
  }

  async _addCachedPretrainedEmbeddingsInBatches(records: GenerationKnowledgeRecord[], batchSize = 16) {
    return attachCachedPretrainedEmbeddingsInBatches(
      records,
      () => this._getPretrainedMetadata(),
      getRecordEmbeddingInput,
      batchSize,
    );
  }

  async putRecords(records: unknown, {
    source: fallbackSource = 'pack',
    batchSize = 250,
    conflictPolicy = 'replace',
    respectVerified = true,
    onProgress,
    prenormalized = false,
  }: PutRecordsOptions = {}) {
    if (!Array.isArray(records)) {
      throw new TypeError('records must be an array.');
    }
    const inputRecords = records as KnowledgeRecordInput[];
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 2000) {
      throw new RangeError('batchSize must be between 1 and 2000.');
    }
    if (!['replace', 'skip'].includes(conflictPolicy)) {
      throw new Error('conflictPolicy must be "replace" or "skip".');
    }
    if (onProgress !== undefined && typeof onProgress !== 'function') {
      throw new TypeError('onProgress must be a function.');
    }

    const seen = new Set<string>();
    const prepared: GenerationKnowledgeRecord[] = inputRecords.map((record) => {
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new TypeError('Every generation record must be an object.');
      }
      const source = requireNonEmptyString(record.source || fallbackSource || 'pack', 'record.source');
      if (prenormalized) {
        return (record.generationId === this.generationId && record.source === source
          ? record
          : { ...record, generationId: this.generationId, source }) as GenerationKnowledgeRecord;
      }
      const normalized = normalizeGenerationRecord(record, source, record.id);
      const recordId = normalized.id;
      const identity = JSON.stringify([source, recordId]);
      if (seen.has(identity)) {
        throw new Error(`Duplicate record identity in generation batch: ${source}/${recordId}.`);
      }
      seen.add(identity);
      return { ...normalized, generationId: this.generationId };
    });

    if (prepared.length === 0) {
      await this._assertWriteBarrierClear();
      return { written: 0, skipped: 0, batches: 0 };
    }
    const pretrainedMetadata = await this._getPretrainedMetadata();
    let written = 0;
    let skipped = 0;
    let batches = 0;

    for (let offset = 0; offset < prepared.length; offset += batchSize) {
      const batch = prepared.slice(offset, offset + batchSize);
      if (pretrainedMetadata?.ready) {
        const needsEmbedding = batch.filter((record) => !record.pretrainedEmbedding);
        if (needsEmbedding.length) {
          await this._addCachedPretrainedEmbeddings(needsEmbedding, pretrainedMetadata);
        }
      }

      const storeNames = this._writeStores([
        GENERATION_STORE_NAMES.records,
        ...GENERATION_POSTING_STORES,
      ]);
      const transaction = this.database.transaction(storeNames, 'readwrite', { durability: 'relaxed' });
      const completed = generationTransactionResult(transaction);
      this._guardWrite(transaction);
      const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
      let batchWritten = 0;
      let batchSkipped = 0;

      for (const canonical of batch) {
        const recordKey = getGenerationRecordIndexKey({
          generationId: this.generationId,
          source: canonical.source,
          recordId: canonical.id,
        });
        const postings = buildGenerationIndexRows(canonical, { generationId: this.generationId });
        const effectivePolicy = respectVerified
          ? resolveRecordConflictPolicy(canonical, conflictPolicy)
          : conflictPolicy;

        if (effectivePolicy === 'replace') {
          recordsStore.put(canonical);
          batchWritten += 1;
          for (const storeName of GENERATION_POSTING_STORES) {
            const postingStore = transaction.objectStore(storeName);
            const oldRows = postingStore.index('record').getAll(IDBKeyRange.only(recordKey));
            oldRows.onerror = () => abortGenerationTransaction(transaction, 'Failed to read existing generation postings.');
            oldRows.onsuccess = () => {
              for (const oldRow of oldRows.result) postingStore.delete(oldRow.key);
              for (const row of postings[storeName]) postingStore.put(row);
            };
          }
        } else {
          const lookup = recordsStore.get([this.generationId, canonical.source, canonical.id]);
          lookup.onerror = () => abortGenerationTransaction(transaction, 'Failed to check existing record in generation.');
          lookup.onsuccess = () => {
            if (lookup.result) {
              batchSkipped += 1;
              return;
            }
            recordsStore.add(canonical);
            batchWritten += 1;
            for (const storeName of GENERATION_POSTING_STORES) {
              const postingStore = transaction.objectStore(storeName);
              for (const row of postings[storeName]) postingStore.put(row);
            }
          };
        }
      }

      await completed;
      written += batchWritten;
      skipped += batchSkipped;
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

    return { written, skipped, batches };
  }

  
/**
 * @param {KnowledgeRecordInput} record
 * @param {{ source?: string }} [options]
 * @returns {Promise<GenerationKnowledgeRecord>}
 */
async putRecord(
  record: KnowledgeRecordInput,
  { source = typeof record?.source === 'string' ? record.source : 'learned' }: { source?: string } = {},
) {
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('record must be an object.');
  }

  assertValidKnowledgeSource(source);

  const normalized = normalizeGenerationRecord(record, source, record.id);
  const recordId = normalized.id;

  const canonical = {
    ...normalized,
    generationId: this.generationId,
    source,
  };

  if (!canonical.pretrainedEmbedding) {
    await this._addCachedPretrainedEmbeddings([canonical]);
  }

  const recordKey = getGenerationRecordIndexKey({
    generationId: this.generationId,
    source,
    recordId,
  });

  const storeNames = this._writeStores([
    GENERATION_STORE_NAMES.records,
    ...GENERATION_POSTING_STORES,
    GENERATION_STORE_NAMES.versions,
  ]);

  const transaction = this.database.transaction(storeNames, 'readwrite');
  const completed = generationTransactionResult(transaction);

  this._guardWrite(transaction);

  const recordsStore = transaction.objectStore(
    GENERATION_STORE_NAMES.records,
  );

  const versionsStore = transaction.objectStore(
    GENERATION_STORE_NAMES.versions,
  );

  let nextRecord: GenerationKnowledgeRecord = canonical;

  const currentRequest = recordsStore.get([
    this.generationId,
    source,
    recordId,
  ]);

  currentRequest.onerror = () => {
    abortGenerationTransaction(
      transaction,
      'Failed to read current generation record.',
    );
  };

  currentRequest.onsuccess = () => {
    const current = currentRequest.result || null;

    const versionsRequest = versionsStore
      .index('generationRecord')
      .getAll([this.generationId, source, recordId]);

    versionsRequest.onerror = () => {
      abortGenerationTransaction(
        transaction,
        'Failed to read generation versions.',
      );
    };

    versionsRequest.onsuccess = () => {
      nextRecord = preserveEmbeddingIfUnchanged(current, canonical);

      queueGenerationVersionChange(
        versionsStore,
        versionsRequest.result,
        current,
        nextRecord,
        source,
        this.generationId,
      );

      recordsStore.put(nextRecord);

      for (const storeName of GENERATION_POSTING_STORES) {
        const postingStore = transaction.objectStore(storeName);

        const oldRowsRequest = postingStore
          .index('record')
          .getAll(IDBKeyRange.only(recordKey));

        oldRowsRequest.onerror = () => {
          abortGenerationTransaction(
            transaction,
            'Failed to clean old generation postings.',
          );
        };

        oldRowsRequest.onsuccess = () => {
          for (const row of oldRowsRequest.result) {
            postingStore.delete(row.key);
          }

          const rows = buildGenerationIndexRows(nextRecord, {
            generationId: this.generationId,
          })[storeName];

          for (const row of rows) {
            postingStore.put(row);
          }
        };
      }
    };
  };

  await completed;

  return nextRecord;
}


  /** @param {{ source?: string, afterId?: string | null, limit?: number, approvedOnly?: boolean, query?: string, categoryId?: string }} [options] */
  async getPage({
    source = 'learned',
    afterId = null,
    limit = 50,
    approvedOnly = true,
    query = '',
    categoryId = '',
  }: GetPageOptions = {}): Promise<GenerationCursorPage<GenerationKnowledgeRecord, string>> {
    assertValidKnowledgeSource(source);
    if (afterId !== null) requireNonEmptyString(afterId, 'afterId');
    if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
      throw new RangeError('limit must be between 1 and 200.');
    }
    const normalizedCategory = normalizeCategoryFilter(categoryId);

    const normalizedQuery = normalizeText(query);
    if (normalizedQuery) {
      const queryTokens = uniqueTrimmedStrings(normalizedQuery.split(' ').filter(Boolean), 12);
      if (!queryTokens.length) {
        return {
          records: [],
          nextCursor: null,
          hasMore: false,
          limit,
          generationId: this.generationId,
          ...(this.expectedPointerRevision != null ? { pointerRevision: this.expectedPointerRevision } : {}),
        };
      }
      const countTransaction = this.database.transaction(
        this._readStores([GENERATION_STORE_NAMES.tokens]),
        'readonly',
      );
      const countDone = generationTransactionResult(countTransaction);
      this._guardRead(countTransaction);
      const tokenIndex = countTransaction.objectStore(GENERATION_STORE_NAMES.tokens)
        .index('generationValueSource');
      const counts = await Promise.all(queryTokens.map(async (token) => ({
        token,
        count: await generationRequestResult(tokenIndex.count([this.generationId, token, source])),
      })));
      await countDone;
      const rarest = selectRarestKeys(counts, 1, 'token')[0];
      if (!rarest) {
        return {
          records: [],
          nextCursor: null,
          hasMore: false,
          limit,
          generationId: this.generationId,
          ...(this.expectedPointerRevision != null ? { pointerRevision: this.expectedPointerRevision } : {}),
        };
      }

      const records: GenerationKnowledgeRecord[] = [];
      const foldedQuery = normalizeSearchText(query);
      let scanAfterId = afterId;
      const candidateBatchSize = 256;
      while (records.length <= limit) {
        const lower = scanAfterId === null
          ? [this.generationId, rarest.token, source, '']
          : [this.generationId, rarest.token, source, scanAfterId];
        const range = IDBKeyRange.bound(
          lower,
          [this.generationId, rarest.token, source, '\uffff'],
          scanAfterId !== null,
          false,
        );
        const transaction = this.database.transaction(
          this._readStores([
            GENERATION_STORE_NAMES.records,
            GENERATION_STORE_NAMES.tokens,
          ]),
          'readonly',
        );
        const completed = generationTransactionResult(transaction);
        this._guardRead(transaction);
        const postings = await generationRequestResult(
          transaction.objectStore(GENERATION_STORE_NAMES.tokens)
            .index('generationValueSourceRecord').getAll(range, candidateBatchSize)
        );
        const recordStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
        const candidates = await Promise.all(postings.map((posting: { recordId: string }) =>
          generationRequestResult(recordStore.get([
            this.generationId,
            source,
            posting.recordId,
          ]))
        ));
        await completed;
        if (!postings.length) break;
        scanAfterId = postings[postings.length - 1].recordId;
        for (const record of candidates) {
          if (!record || (approvedOnly && record.status !== 'approved')) continue;
          if (!matchesRecordCategory(record, normalizedCategory)) continue;
          if (matchesRecordSearchQuery(record, normalizedQuery, foldedQuery)) {
            records.push(record);
            if (records.length > limit) break;
          }
        }
        if (postings.length < candidateBatchSize) break;
      }
      const hasMore = records.length > limit;
      const pageRecords = hasMore ? records.slice(0, limit) : records;
      return {
        records: pageRecords,
        nextCursor: hasMore ? pageRecords.at(-1)?.id ?? null : null,
        hasMore,
        limit,
        generationId: this.generationId,
        ...(this.expectedPointerRevision != null ? { pointerRevision: this.expectedPointerRevision } : {}),
      };
    }

    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.records]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const lower = afterId === null
      ? [this.generationId, source, '']
      : [this.generationId, source, afterId];
    const request = store.openCursor(IDBKeyRange.lowerBound(lower, afterId !== null));
    const records: GenerationKnowledgeRecord[] = [];
    let hasMore = false;
    const cursorTask = new Promise<void>((resolve, reject) => {
      request.onerror = () => reject(
        request.error || new Error('Unable to read a generation knowledge page.')
      );
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) {
          resolve();
          return;
        }
        const record = cursor.value;
        if (record.generationId !== this.generationId || record.source !== source) {
          resolve();
          return;
        }
        if ((!approvedOnly || record.status === 'approved') &&
          matchesRecordCategory(record, normalizedCategory)) {
          records.push(record);
          if (records.length > limit) {
            hasMore = true;
            resolve();
            return;
          }
        }
        cursor.continue();
      };
    });

    try {
      await cursorTask;
      await completed;
    } catch (error) {
      await completed.catch(() => {});
      throw error;
    }

    const pageRecords = hasMore ? records.slice(0, limit) : records;
    return {
      records: pageRecords,
      nextCursor: hasMore ? pageRecords.at(-1)?.id ?? null : null,
      hasMore,
      limit,
      generationId: this.generationId,
      ...(this.expectedPointerRevision != null ? { pointerRevision: this.expectedPointerRevision } : {}),
    };
  }

  /** @param {string | null} [source=null] */
  /** @param {'bundled' | 'custom' | 'learned' | 'pack' | null} [source] */
  async countRecords(source: KnowledgeSource | string | null = null) {
    if (source !== null) assertValidKnowledgeSource(source);
    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.records]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const countIndex = store.index('generationSource');
    const count = source === null
      ? await Promise.all(KNOWLEDGE_SOURCES.map((entrySource) =>
        generationRequestResult(countIndex.count([this.generationId, entrySource]))
      )).then((counts) => counts.reduce((total, value) => total + value, 0))
      : await generationRequestResult(countIndex.count([this.generationId, source]));
    await completed;
    return count;
  }

  /** @param {{ source?: string, offset?: number, limit?: number, approvedOnly?: boolean, query?: string }} [options] */
  async listRecords({
    source = 'learned',
    offset = 0,
    limit = 50,
    approvedOnly = true,
    query = '',
  }: ListRecordsOptions = {}) {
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
      const page = await this.getPage({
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
      generationId: this.generationId,
    };
  }

  /** @param {string[]} ids @param {{ source?: string }} [options] */
  async getRecordsByIds(ids: unknown, { source = 'learned' }: { source?: string } = {}) {
    if (!Array.isArray(ids)) throw new TypeError('ids must be an array.');
    requireNonEmptyString(source, 'source');
    const uniqueIds = [...new Set((ids as unknown[]).map((id) => requireNonEmptyString(id, 'recordId')))];
    if (!uniqueIds.length) return [];

    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.records]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const requests = uniqueIds.map((id) => generationRequestResult(
      store.get([this.generationId, source, id])
    ));
    const records = await Promise.all(requests) as Array<GenerationKnowledgeRecord | undefined>;
    await completed;
    return records.filter((record): record is GenerationKnowledgeRecord => Boolean(record));
  }

  async getRecord(source: string, recordId: string): Promise<GenerationKnowledgeRecord | null> {
    requireNonEmptyString(source, 'source');
    assertValidKnowledgeSource(source);
    requireNonEmptyString(recordId, 'recordId');
    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.records]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const request = transaction.objectStore(GENERATION_STORE_NAMES.records)
      .get([this.generationId, source, recordId]);
    const record = await generationRequestResult(request) as GenerationKnowledgeRecord | undefined;
    await completed;
    return record ?? null;
  }

  async _replaceRecordsByIndex(
    indexName: string,
    indexKey: IDBValidKey,
    records: unknown,
    source: string,
    { prenormalized = false }: { prenormalized?: boolean } = {},
  ) {
    if (!Array.isArray(records)) throw new TypeError('records must be an array.');
    const inputRecords = records as KnowledgeRecordInput[];
    const seen = new Set<string>();
    const canonicalList: GenerationKnowledgeRecord[] = inputRecords.map((record) => {
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new TypeError('Every replacement record must be an object.');
      }
      if (prenormalized) {
        return (record.generationId === this.generationId && record.source === source
          ? record
          : { ...record, generationId: this.generationId, source }) as GenerationKnowledgeRecord;
      }
      const normalized = normalizeGenerationRecord(record, source, record.id);
      const recordId = normalized.id;
      if (seen.has(recordId)) throw new Error(`Duplicate record identity in replacement: ${recordId}.`);
      seen.add(recordId);
      return { ...normalized, generationId: this.generationId, source };
    });
    const needsEmbedding = canonicalList.filter((record) => !record.pretrainedEmbedding);
    if (needsEmbedding.length) {
      await this._addCachedPretrainedEmbeddingsInBatches(needsEmbedding);
    }
    const prepared = canonicalList.map((canonical) => ({
      canonical,
      postings: buildGenerationIndexRows(canonical, { generationId: this.generationId }),
    }));

    const storeNames = this._writeStores([
      GENERATION_STORE_NAMES.records,
      ...GENERATION_POSTING_STORES,
      GENERATION_STORE_NAMES.versions,
    ]);
    const transaction = this.database.transaction(storeNames, 'readwrite', { durability: 'relaxed' });
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const currentRequest = recordsStore.index(indexName).getAll(IDBKeyRange.only(indexKey));
    currentRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to load records for replacement.');
    currentRequest.onsuccess = () => {
      const currentRecords = currentRequest.result as GenerationKnowledgeRecord[];
      const currentById = new Map(currentRecords.map((record) => [record.id, record]));
      const nextById = new Map(prepared.map((item) => [item.canonical.id, item]));
      const recordIds = new Set([...currentById.keys(), ...nextById.keys()]);
      const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);

      for (const id of recordIds) {
        const current = currentById.get(id) || null;
        const nextItem = nextById.get(id) || null;
        const next = nextItem?.canonical || null;
        const versionsRequest = versionsStore.index('generationRecord')
          .getAll([this.generationId, source, id]);
        versionsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read versions during replacement.');
        versionsRequest.onsuccess = () => {
          queueGenerationVersionChange(
            versionsStore,
            versionsRequest.result,
            current,
            next,
            source,
            this.generationId,
          );
          if (next) recordsStore.put(next);
          else if (current) recordsStore.delete([this.generationId, source, id]);
        };

        const recordKey = getGenerationRecordIndexKey({
          generationId: this.generationId,
          source,
          recordId: id,
        });
        for (const storeName of GENERATION_POSTING_STORES) {
          const postingStore = transaction.objectStore(storeName);
          const oldRows = postingStore.index('record').getAll(IDBKeyRange.only(recordKey));
          oldRows.onerror = () => abortGenerationTransaction(transaction, 'Failed to update postings during replacement.');
          oldRows.onsuccess = () => {
            for (const row of oldRows.result) postingStore.delete(row.key);
            if (nextItem) {
              for (const row of nextItem.postings[storeName]) postingStore.put(row);
            }
          };
        }
      }
    };

    await completed;
    return { written: prepared.length };
  }

  async replaceSource(
    source: KnowledgeSource | string,
    records: unknown,
    { prenormalized = false }: { prenormalized?: boolean } = {},
  ) {
    assertValidKnowledgeSource(source);
    return this._replaceRecordsByIndex(
      'generationSource',
      [this.generationId, source],
      records,
      source,
      { prenormalized },
    );
  }

  async replacePack(
    packId: string,
    records: unknown,
    { prenormalized = false }: { prenormalized?: boolean } = {},
  ) {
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
    const result = await this._replaceRecordsByIndex(
      'generationPackSource',
      [this.generationId, packId, 'pack'],
      prepared,
      'pack',
      { prenormalized },
    );
    return { packId, written: result.written };
  }

  async removePack(packId: string) {
    if (typeof packId !== 'string' || !packId.trim()) return false;
    const storeNames = this._writeStores([
      GENERATION_STORE_NAMES.records,
      ...GENERATION_POSTING_STORES,
      GENERATION_STORE_NAMES.versions,
    ]);
    const transaction = this.database.transaction(storeNames, 'readwrite');
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const recordsRequest = recordsStore.index('generationPackSource')
      .getAll([this.generationId, packId, 'pack']);
    recordsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to locate pack records.');
    recordsRequest.onsuccess = () => {
      const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
      for (const record of recordsRequest.result) {
        const recordKey = getGenerationRecordIndexKey({
          generationId: this.generationId,
          source: 'pack',
          recordId: record.id,
        });
        recordsStore.delete([this.generationId, 'pack', record.id]);
        const versionsRequest = versionsStore.index('generationRecord')
          .getAll([this.generationId, 'pack', record.id]);
        versionsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read pack versions.');
        versionsRequest.onsuccess = () => {
          for (const version of versionsRequest.result) {
            if (version.status === 'active') {
              versionsStore.put({ ...version, status: 'superseded' });
            }
          }
        };
        for (const storeName of GENERATION_POSTING_STORES) {
          const postingStore = transaction.objectStore(storeName);
          const oldRows = postingStore.index('record').getAll(IDBKeyRange.only(recordKey));
          oldRows.onerror = () => abortGenerationTransaction(transaction, 'Failed to clear pack postings.');
          oldRows.onsuccess = () => {
            for (const row of oldRows.result) postingStore.delete(row.key);
          };
        }
      }
    };
    await completed;
    return true;
  }

  async deleteRecord(source: string, recordId: string) {
    requireNonEmptyString(source, 'source');
    assertValidKnowledgeSource(source);
    requireNonEmptyString(recordId, 'recordId');
    const recordKey = getGenerationRecordIndexKey({
      generationId: this.generationId,
      source,
      recordId,
    });
    const storeNames = this._writeStores([
      GENERATION_STORE_NAMES.records,
      ...GENERATION_POSTING_STORES,
      GENERATION_STORE_NAMES.versions,
    ]);
    const transaction = this.database.transaction(storeNames, 'readwrite');
    const completed = generationTransactionResult(transaction);
    completed.catch(() => {});
    try {
      this._guardWrite(transaction);
      const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
      const versionsRequest = versionsStore.index('generationRecord')
        .getAll([this.generationId, source, recordId]);
      versionsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read record versions.');
      versionsRequest.onsuccess = () => {
        for (const version of versionsRequest.result) {
          if (version.status === 'active') {
            versionsStore.put({ ...version, status: 'superseded' });
          }
        }
      };

      for (const storeName of GENERATION_POSTING_STORES) {
        const postingStore = transaction.objectStore(storeName);
        const oldRows = postingStore.index('record').getAll(IDBKeyRange.only(recordKey));
        oldRows.onerror = () => abortGenerationTransaction(transaction, 'Failed to clear record postings.');
        oldRows.onsuccess = () => {
          for (const row of oldRows.result) postingStore.delete(row.key);
        };
      }

      transaction.objectStore(GENERATION_STORE_NAMES.records)
        .delete([this.generationId, source, recordId]);
    } catch (error) {
      abortGenerationTransaction(
        transaction,
        error instanceof Error ? error.message : 'Generation delete aborted.',
      );
      throw error;
    }

    await completed;
    return true;
  }

  async _searchByPosting(
    storeName: (typeof GENERATION_POSTING_STORES)[number],
    value: string,
    {
      source,
      approvedOnly = false,
      limit = 200,
    }: PostingSearchOptions = {},
  ): Promise<GenerationKnowledgeRecord[]> {
    if (!GENERATION_POSTING_STORES.includes(storeName)) {
      throw new TypeError('Unknown generation posting store.');
    }
    requireNonEmptyString(value, 'lookup value');
    if (source !== undefined) requireNonEmptyString(source, 'source');
    if (!Number.isInteger(limit) || limit < 1 || limit > 5000) {
      throw new RangeError('limit must be between 1 and 5000.');
    }

    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.records, storeName]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const postingIndex = transaction.objectStore(storeName)
      .index(source === undefined ? 'generationValue' : 'generationValueSource');
    const postingKey = source === undefined
      ? [this.generationId, value]
      : [this.generationId, value, source];
    const records = await new Promise<GenerationKnowledgeRecord[]>((resolve, reject) => {
      const cursorRequest = postingIndex.openCursor(IDBKeyRange.only(postingKey));
      const matches: GenerationKnowledgeRecord[] = [];
      cursorRequest.onerror = () => reject(
        cursorRequest.error || new Error('Unable to read generation lookup postings.')
      );
      cursorRequest.onsuccess = () => {
        const cursor = cursorRequest.result;
        if (!cursor || matches.length >= limit) {
          resolve(matches);
          return;
        }

        const posting = cursor.value;
        const recordRequest = recordsStore.get([
          this.generationId,
          posting.source,
          posting.recordId,
        ]);
        recordRequest.onerror = () => reject(
          recordRequest.error || new Error('Unable to read a generation lookup candidate.')
        );
        recordRequest.onsuccess = () => {
          const record = recordRequest.result;
          if (record && (!approvedOnly || record.status === 'approved')) {
            matches.push(record);
          }
          if (matches.length >= limit) resolve(matches);
          else cursor.continue();
        };
      };
    });

    await completed;
    return records;
  }

  /**
   * @param {string} query
   * @param {{ source?: string | null, maxCandidates?: number, limitPerTerm?: number, maxIndexedTerms?: number, minScore?: number, pretrainedQueryVector?: Float32Array }} [options]
   * @returns {Promise<GenerationKnowledgeRecord[]>}
   */
  async searchHybridCandidates(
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
      this.searchCandidates(query, {
        source,
        maxCandidates: lexicalLimit,
        limitPerTerm,
        maxIndexedTerms,
      }),
      pretrainedQueryVector instanceof Float32Array
        ? this.searchPretrainedVectors(pretrainedQueryVector, {
          source,
          limit: vectorLimit,
          candidateLimit,
          minScore,
        })
        : this.searchKnowledgeVectors(query, {
          source,
          limit: vectorLimit,
          candidateLimit,
          minScore,
        }),
    ]);

    return mergeHybridRankedCandidates(vectorResults, lexical, maxCandidates);
  }

  async _queryRarestVectorPostingCandidates({
    storeName,
    keys,
    source = null,
    candidateLimit,
    predicate = null,
  }: {
    storeName: (typeof GENERATION_POSTING_STORES)[number];
    keys: string[];
    source?: string | null;
    candidateLimit: number;
    predicate?: ((record: GenerationKnowledgeRecord) => boolean) | null;
  }): Promise<GenerationKnowledgeRecord[]> {
    const transaction = this.database.transaction(
      this._readStores([storeName]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const index = transaction.objectStore(storeName)
      .index(source === null ? 'generationValue' : 'generationValueSource');
    const counts = await Promise.all(keys.map(async (key) => ({
      key,
      count: await generationRequestResult(index.count(
        source === null
          ? [this.generationId, key]
          : [this.generationId, key, source]
      )),
    })));
    await completed;

    const rarestKeys = selectRarestKeys(counts, 6);
    if (!rarestKeys.length) return [];
    const groups = await Promise.all(rarestKeys.map(({ key }) =>
      this._searchByPosting(storeName, key, {
        source: source || undefined,
        limit: candidateLimit,
      })
    ));
    return collectUniqueApprovedRecords(groups, source, predicate);
  }

  /**
   * @param {Float32Array} queryVector
   * @param {{ source?: string | null, limit?: number, candidateLimit?: number, minScore?: number }} [options]
   * @returns {Promise<KnowledgeSearchResult[]>}
   */
  async searchPretrainedVectors(
    queryVector: Float32Array,
    {
      source = null,
      limit = 20,
      candidateLimit = 500,
      minScore = 0.05,
    }: VectorSearchOptions = {},
  ): Promise<KnowledgeSearchResult[]> {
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

    const vectorKeys = pretrainedEmbeddingKeys(queryVector);
    if (!vectorKeys.length) return [];
    const candidates = await this._queryRarestVectorPostingCandidates({
      storeName: GENERATION_STORE_NAMES.pretrainedVectors,
      keys: vectorKeys,
      source,
      candidateLimit,
      predicate: (record) => record.pretrainedEmbedding instanceof Int8Array,
    });
    const postingResults = candidates.length
      ? rankVectorMatches(
        candidates,
        (record) => cosineQuantizedEmbedding(record.pretrainedEmbedding as Int8Array, queryVector),
        { limit: Math.max(limit, candidateLimit), minScore },
      )
      : [];

    const cacheKey = `${this.database.name || 'demi'}:${this.generationId}`;
    const cached = pretrainedUsearchIndexCache.get(cacheKey);
    if (!cached?.index || cached.generationId !== this.generationId) {
      return postingResults.slice(0, limit);
    }

    try {
      const wanted = Math.min(1000, Math.max(limit * 4, Math.min(candidateLimit, 1000)));
      const matches = cached.index.search(queryVector, wanted);
      const groupedIds = new Map<string, string[]>();
      for (const match of matches) {
        const identity = cached.keyToRecord.get(match.key);
        if (!identity || (source !== null && identity.source !== source)) continue;
        const ids = groupedIds.get(identity.source) || [];
        ids.push(identity.id);
        groupedIds.set(identity.source, ids);
      }

      const currentGroups = await Promise.all([...groupedIds].map(async ([recordSource, ids]) => ({
        source: recordSource,
        records: await this.getRecordsByIds(ids, { source: recordSource }),
      })));
      const currentByIdentity = new Map<string, GenerationKnowledgeRecord>();
      for (const group of currentGroups) {
        for (const record of group.records) {
          if (record.pretrainedEmbedding instanceof Int8Array &&
            record.pretrainedEmbeddingVersion === PRETRAINED_EMBEDDING_VERSION) {
            currentByIdentity.set(`${group.source}::${record.id}`, record);
          }
        }
      }

      const usearchResults = matches.flatMap((match) => {
        const identity = cached.keyToRecord.get(match.key);
        if (!identity) return [];
        const record = currentByIdentity.get(`${identity.source}::${identity.id}`);
        const score = match.score;
        if (!record || score < minScore) return [];
        return [{ record, score }];
      });

      const merged = new Map();
      for (const result of [...postingResults, ...usearchResults]) {
        const identity = `${result.record.source}::${result.record.id}`;
        const previous = merged.get(identity);
        if (!previous || result.score > previous.score) merged.set(identity, result);
      }
      return [...merged.values()]
        .sort((left, right) => right.score - left.score)
        .slice(0, limit);
    } catch (error) {
      console.warn('Demi: USearch query failed; using IndexedDB vector postings.', error);
      return postingResults.slice(0, limit);
    }
  }

  /**
   * @param {string} query
   * @param {{ source?: string | null, limit?: number, candidateLimit?: number, minScore?: number }} [options]
   * @returns {Promise<KnowledgeSearchResult[]>}
   */
  async searchVectors(
    query: string,
    {
      source = null,
      limit = 20,
      candidateLimit = 500,
      minScore = 0.05,
    }: VectorSearchOptions = {},
  ): Promise<KnowledgeSearchResult[]> {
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
    const candidates = await this._queryRarestVectorPostingCandidates({
      storeName: GENERATION_STORE_NAMES.vectors,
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

  /**
   * @param {string} query
   * @param {{ limitPerTerm?: number, maxCandidates?: number, maxIndexedTerms?: number, source?: string | null }} [options]
   * @returns {Promise<KnowledgeSearchResult[]>}
   */
  async searchCandidates(
    query: string,
    {
      limitPerTerm = 120,
      maxCandidates = 1200,
      maxIndexedTerms = 6,
      source = null,
    }: {
      limitPerTerm?: number;
      maxCandidates?: number;
      maxIndexedTerms?: number;
      source?: string | null;
    } = {},
  ): Promise<GenerationKnowledgeRecord[]> {
    const normalizedQuery = normalizeText(query);
    if (!normalizedQuery) return [];
    if (source !== null) assertValidKnowledgeSource(source);
    if (!Number.isInteger(limitPerTerm) || limitPerTerm < 1 || limitPerTerm > 5000 ||
      !Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 10000 ||
      !Number.isInteger(maxIndexedTerms) || maxIndexedTerms < 1 || maxIndexedTerms > 12) {
      throw new RangeError('Invalid generation search limits.');
    }

    const queryTokens = uniqueTrimmedStrings(normalizedQuery.split(' ').filter(Boolean), 12);
    const transaction = this.database.transaction(
      this._readStores([
        GENERATION_STORE_NAMES.records,
        GENERATION_STORE_NAMES.tokens,
      ]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const exactIndex = recordsStore.index('generationQuestionSource');
    const tokenIndex = transaction.objectStore(GENERATION_STORE_NAMES.tokens)
      .index(source === null ? 'generationValue' : 'generationValueSource');
    const sources = source === null ? ['learned', 'custom', 'bundled', 'pack'] : [source];
    const exactRequests = sources.map((recordSource) => generationRequestResult(
      exactIndex.getAll([
        this.generationId,
        normalizedQuery,
        recordSource,
      ], limitPerTerm)
    ));
    const tokenCountRequests = queryTokens.map(async (token) => ({
      token,
      count: await generationRequestResult(tokenIndex.count(
        source === null
          ? [this.generationId, token]
          : [this.generationId, token, source]
      )),
    }));
    const [exactGroups, tokenCounts] = await Promise.all([
      Promise.all(exactRequests),
      Promise.all(tokenCountRequests),
    ]);
    await completed;

    const rarestTokens = selectRarestKeys(tokenCounts, maxIndexedTerms, 'token');
    const [aliasRecords, tokenGroups] = await Promise.all([
      this.searchByAlias(normalizedQuery, {
        ...(source !== null ? { source } : {}),
        limit: limitPerTerm,
      }),
      Promise.all(rarestTokens.map(({ token }) => this.searchByToken(token, {
        source: source || undefined,
        limit: limitPerTerm,
      }))),
    ]);

    return rankLexicalCandidates([...exactGroups, aliasRecords, ...tokenGroups].flat(), {
      queryTokens,
      normalizedQuery,
      source,
      maxCandidates,
    });
  }

  /** @param {string} token */
  async searchByToken(
    token: string,
    options: PostingSearchOptions = {},
  ): Promise<GenerationKnowledgeRecord[]> {
    return this._searchByPosting(GENERATION_STORE_NAMES.tokens, token, options);
  }

  /** @param {string} alias */
  async searchByAlias(
    alias: string,
    options: PostingSearchOptions = {},
  ): Promise<GenerationKnowledgeRecord[]> {
    return this._searchByPosting(GENERATION_STORE_NAMES.aliases, alias, options);
  }

  /** @param {string} vectorKey */
  async searchByVectorKey(
    vectorKey: string,
    options: PostingSearchOptions = {},
  ): Promise<GenerationKnowledgeRecord[]> {
    return this._searchByPosting(GENERATION_STORE_NAMES.vectors, vectorKey, options);
  }

  /** @param {string} vectorKey */
  async searchByPretrainedVectorKey(
    vectorKey: string,
    options: PostingSearchOptions = {},
  ): Promise<GenerationKnowledgeRecord[]> {
    return this._searchByPosting(GENERATION_STORE_NAMES.pretrainedVectors, vectorKey, options);
  }

  async putVersions(
    versions: unknown[],
    { ignoreConflicts = false }: { ignoreConflicts?: boolean } = {},
  ): Promise<{ written: number; skipped: number }> {
    if (!Array.isArray(versions)) throw new TypeError('versions must be an array.');
    const prepared = versions.map((version) => {
      if (!version || typeof version !== 'object' || Array.isArray(version)) {
        throw new TypeError('Every generation version must be an object.');
      }
      const input = version as KnowledgeRecordInput;
      const source = requireNonEmptyString(input.source, 'version.source');
      const recordId = requireNonEmptyString(input.recordId, 'version.recordId');
      const versionId = requireNonEmptyString(input.versionId, 'version.versionId');
      return {
        ...input,
        generationId: this.generationId,
        source,
        recordId,
        versionId,
      };
    });
    const seen = new Set<string>();
    for (const version of prepared) {
      const key = JSON.stringify([version.source, version.recordId, version.versionId]);
      if (seen.has(key)) throw new Error('Duplicate version identity in generation batch.');
      seen.add(key);
    }
    if (!prepared.length) return { written: 0, skipped: 0 };
    const transaction = this.database.transaction(this._writeStores([GENERATION_STORE_NAMES.versions]), 'readwrite');
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    let written = 0;
    let skipped = 0;
    for (const version of prepared) {
      const key = [this.generationId, version.source, version.recordId, version.versionId];
      const request = store.get(key);
      request.onerror = () => abortGenerationTransaction(transaction, 'Failed to check existing generation version.');
      request.onsuccess = () => {
        if (request.result) {
          if (!ignoreConflicts &&
            JSON.stringify(canonicalizeValue(request.result)) !== JSON.stringify(canonicalizeValue(version))) {
            abortGenerationTransaction(transaction, 'Conflicting version entry.');
            return;
          }
          skipped += 1;
          return;
        }
        store.add(version);
        written += 1;
      };
    }
    await completed;
    return { written, skipped };
  }

  async getVersions(
    source: string,
    recordId: string,
  ): Promise<GenerationVersionRecord[]> {
    requireNonEmptyString(source, 'source');
    requireNonEmptyString(recordId, 'recordId');
    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.versions]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const request = transaction.objectStore(GENERATION_STORE_NAMES.versions)
      .index('generationRecord')
      .getAll([this.generationId, source, recordId]);
    const versions = await generationRequestResult(request);
    await completed;
    return versions.sort((left: GenerationVersionRecord, right: GenerationVersionRecord) =>
      String(left.recordedAt || left.createdAt || '').localeCompare(
        String(right.recordedAt || right.createdAt || '')
      )
    );
  }

  async _readGenerationCursorPage<TRecord extends KnowledgeRecordInput, TCursor extends IDBValidKey>({
    storeName,
    lower,
    limit,
    errorMessage,
    getNextCursor,
  }: {
    storeName: string;
    lower: IDBKeyRange;
    limit: number;
    errorMessage: string;
    getNextCursor: (record: TRecord) => TCursor;
  }): Promise<GenerationCursorPage<TRecord, TCursor>> {
    const transaction = this.database.transaction(
      this._readStores([storeName]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const request = transaction.objectStore(storeName).openCursor(lower);
    const records: TRecord[] = [];
    let nextCursor: TCursor | null = null;
    let hasMore = false;
    const cursorTask = new Promise<void>((resolve, reject) => {
      request.onerror = () => reject(request.error || new Error(errorMessage));
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) {
          resolve();
          return;
        }
        const entry = cursor.value as TRecord;
        if (entry.generationId !== this.generationId) {
          resolve();
          return;
        }
        if (records.length === limit) {
          hasMore = true;
          resolve();
          return;
        }
        records.push(entry);
        nextCursor = getNextCursor(entry);
        cursor.continue();
      };
    });
    try {
      await cursorTask;
      await completed;
    } catch (error) {
      await completed.catch(() => {});
      throw error;
    }
    return {
      records,
      nextCursor: hasMore ? nextCursor : null,
      hasMore,
      limit,
      generationId: this.generationId,
      ...(this.expectedPointerRevision != null ? { pointerRevision: this.expectedPointerRevision } : {}),
    };
  }

  /** @param {{ afterKey?: string[] | null, limit?: number }} [options] */
  async getVersionPage({
    afterKey = null,
    limit = 200,
  }: {
    afterKey?: string[] | null;
    limit?: number;
  } = {}): Promise<GenerationCursorPage<GenerationVersionRecord, string[]>> {
    if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
      (afterKey !== null && (!Array.isArray(afterKey) || afterKey.length !== 3 ||
        afterKey.some((part) => typeof part !== 'string' || !part)))) {
      throw new RangeError('Invalid generation version page cursor or limit.');
    }
    const lower = afterKey === null
      ? IDBKeyRange.lowerBound([this.generationId, '', '', ''])
      : IDBKeyRange.lowerBound([this.generationId, ...afterKey], true);
    return this._readGenerationCursorPage({
      storeName: GENERATION_STORE_NAMES.versions,
      lower,
      limit,
      errorMessage: 'Unable to read a generation version page.',
      getNextCursor: (version: GenerationVersionRecord) => [version.source, version.recordId, version.versionId],
    });
  }

  /** @param {{ afterId?: string | null, limit?: number }} [options] */
  async getReviewPage({
    afterId = null,
    limit = 200,
  }: {
    afterId?: string | null;
    limit?: number;
  } = {}): Promise<GenerationCursorPage<GenerationReviewProposal, string>> {
    if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
      (afterId !== null && (typeof afterId !== 'string' || !afterId))) {
      throw new RangeError('Invalid generation review page cursor or limit.');
    }
    const lower = afterId === null
      ? IDBKeyRange.lowerBound([this.generationId, ''])
      : IDBKeyRange.lowerBound([this.generationId, afterId], true);
    return this._readGenerationCursorPage({
      storeName: GENERATION_STORE_NAMES.reviews,
      lower,
      limit,
      errorMessage: 'Unable to read a generation review page.',
      getNextCursor: (proposal: GenerationReviewProposal) => proposal.proposalId,
    });
  }

  /** @param {KnowledgeHistoryInput} [history] */
  async mergeHistory({ versions = [], reviews = [] }: KnowledgeHistoryInput = {}) {
    if (!hasValidKnowledgeHistoryEntries(versions, reviews)) {
      throw new TypeError('Generation history is invalid.');
    }
    const preparedVersions = versions.map((version) => ({
      ...version,
      generationId: this.generationId,
    })) as GenerationVersionRecord[];
    const preparedReviews = reviews.map((proposal) => ({
      ...proposal,
      generationId: this.generationId,
    })) as GenerationReviewProposal[];
    const transaction = this.database.transaction(
      this._writeStores([
        GENERATION_STORE_NAMES.versions,
        GENERATION_STORE_NAMES.reviews,
      ]),
      'readwrite',
    );
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    const reviewsStore = transaction.objectStore(GENERATION_STORE_NAMES.reviews);

    for (const version of preparedVersions) {
      const key = [this.generationId, version.source, version.recordId, version.versionId];
      const request = versionsStore.get(key);
      request.onerror = () => abortGenerationTransaction(transaction, 'Failed to read version during history merge.');
      request.onsuccess = () => {
        const existing = request.result;
        if (!existing) versionsStore.add(version);
        else if (JSON.stringify(canonicalizeValue(existing)) !== JSON.stringify(canonicalizeValue(version))) {
          abortGenerationTransaction(transaction, 'Conflicting version record during history merge.');
        }
      };
    }
    for (const proposal of preparedReviews) {
      const request = reviewsStore.get([this.generationId, proposal.proposalId]);
      request.onerror = () => abortGenerationTransaction(transaction, 'Failed to read review during history merge.');
      request.onsuccess = () => {
        if (!request.result) reviewsStore.add(proposal);
      };
    }
    await completed;
    return true;
  }

  async putReviewProposals(
    proposals: unknown[],
    { ignoreConflicts = false }: { ignoreConflicts?: boolean } = {},
  ): Promise<{ written: number; skipped: number }> {
    if (!Array.isArray(proposals)) throw new TypeError('proposals must be an array.');
    const prepared = proposals.map((proposal) => {
      if (!proposal || typeof proposal !== 'object' || Array.isArray(proposal)) {
        throw new TypeError('Every generation review proposal must be an object.');
      }
      const input = proposal as KnowledgeRecordInput;
      return {
        ...input,
        generationId: this.generationId,
        proposalId: requireNonEmptyString(input.proposalId, 'proposal.proposalId'),
        status: requireNonEmptyString(input.status, 'proposal.status'),
      };
    });
    const seen = new Set<string>();
    for (const proposal of prepared) {
      if (seen.has(proposal.proposalId)) throw new Error('Duplicate proposal identity in generation batch.');
      seen.add(proposal.proposalId);
    }
    if (!prepared.length) return { written: 0, skipped: 0 };
    const transaction = this.database.transaction(
      this._writeStores([GENERATION_STORE_NAMES.reviews]),
      'readwrite',
    );
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
    let written = 0;
    let skipped = 0;
    for (const proposal of prepared) {
      const key = [this.generationId, proposal.proposalId];
      const request = store.get(key);
      request.onerror = () => abortGenerationTransaction(transaction, 'Failed to check existing review proposal.');
      request.onsuccess = () => {
        if (request.result) {
          if (!ignoreConflicts &&
            JSON.stringify(canonicalizeValue(request.result)) !== JSON.stringify(canonicalizeValue(proposal))) {
            abortGenerationTransaction(transaction, 'Conflicting review proposal.');
            return;
          }
          skipped += 1;
          return;
        }
        store.add(proposal);
        written += 1;
      };
    }
    await completed;
    return { written, skipped };
  }

  async getReviewProposals({ status }: { status?: string } = {}): Promise<GenerationReviewProposal[]> {
    if (status !== undefined) requireNonEmptyString(status, 'status');
    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.reviews]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const index = transaction.objectStore(GENERATION_STORE_NAMES.reviews)
      .index('generationStatus');
    const key = status === undefined
      ? IDBKeyRange.bound([this.generationId, ''], [this.generationId, '\uffff'])
      : IDBKeyRange.only([this.generationId, status]);
    const proposals = await generationRequestResult(index.getAll(key));
    await completed;
    return proposals.sort((left: GenerationReviewProposal, right: GenerationReviewProposal) =>
      String(left.createdAt || '').localeCompare(String(right.createdAt || ''))
    );
  }


  /**
   * @param {CreateReviewProposalOptions} options
   * @returns {Promise<GenerationReviewProposal | undefined>}
   */
  async createReviewProposal({
    recordId,
    source = 'learned',
    proposedRecord,
    similarity,
  }: CreateReviewProposalOptions): Promise<GenerationReviewProposal> {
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
    const storeNames = this._writeStores([
      GENERATION_STORE_NAMES.records,
      GENERATION_STORE_NAMES.versions,
      GENERATION_STORE_NAMES.reviews,
    ]);
    const transaction = this.database.transaction(storeNames, 'readwrite');
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    const reviewsStore = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
    let createdProposal: GenerationReviewProposal | undefined;

    const currentRequest = recordsStore.get([this.generationId, source, recordId]);
    currentRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read target record for proposal.');
    currentRequest.onsuccess = () => {
      const current = currentRequest.result;
      if (!current) {
        abortGenerationTransaction(transaction, 'Cannot create proposal for missing record.');
        return;
      }
      const versionsRequest = versionsStore.index('generationRecord')
        .getAll([this.generationId, source, recordId]);
      versionsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read versions for proposal.');
      versionsRequest.onsuccess = () => {
        const currentSignature = JSON.stringify(generationRecordSnapshot(current));
        let base = versionsRequest.result.find((version: GenerationVersionRecord) =>
          JSON.stringify(generationRecordSnapshot(version.content)) === currentSignature
        );
        if (!base) {
          const now = new Date().toISOString();
          base = {
            generationId: this.generationId,
            source,
            recordId,
            versionId: createUniqueId(),
            content: generationRecordSnapshot(current),
            createdAt: typeof current.createdAt === 'string'
              ? current.createdAt
              : (typeof current.updatedAt === 'string' ? current.updatedAt : now),
            recordedAt: getNextMonotonicVersionTimestamp(versionsRequest.result, now),
            status: 'active',
          };
          versionsStore.put(base);
        }

        const proposalId = createUniqueId('review');
        createdProposal = {
          proposalId,
          generationId: this.generationId,
          source,
          recordId,
          originalRecord: current,
          proposedRecord: normalizedProposal,
          basedOnVersionId: base.versionId,
          similarity: Number.isFinite(similarity) ? similarity : null,
          status: 'pending_review',
          createdAt: new Date().toISOString(),
        };
        reviewsStore.add(createdProposal);
      };
    };

    await completed;
    return createdProposal as GenerationReviewProposal;
  }

  /**
   * Accepts a review proposal as one atomic generation mutation.
   * Canonical data, every derived posting, pretrained embedding (when ready),
   * version history, and review status commit together. A proposal based on
   * a changed/missing record is marked stale without changing the record or postings.
   *
   * @param {string} proposalId
   * @param {{ reviewedAt?: string }} [options]
   * @returns {Promise<ReviewResolution | undefined>}
   */
  async acceptReviewProposal(
    proposalId: string,
    {
      reviewedAt = new Date().toISOString(),
    }: { reviewedAt?: string } = {},
  ): Promise<ReviewResolution> {
    requireNonEmptyString(proposalId, 'proposalId');
    requireNonEmptyString(reviewedAt, 'reviewedAt');
    if (!Number.isFinite(Date.parse(reviewedAt))) {
      throw new TypeError('reviewedAt must be a valid date string.');
    }

    // Precompute optional pretrained embedding outside the IDB write transaction.
    let precomputedAccepted: GenerationKnowledgeRecord | null = null;
    const readTx = this.database.transaction(GENERATION_STORE_NAMES.reviews, 'readonly');
    const readDone = generationTransactionResult(readTx);
    const initialProposal = await generationRequestResult(
      readTx.objectStore(GENERATION_STORE_NAMES.reviews).get([this.generationId, proposalId])
    );
    await readDone;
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
        generationId: this.generationId,
      };
      await this._addCachedPretrainedEmbeddings([precomputedAccepted]);
    }

    const storeNames = this._writeStores([
      GENERATION_STORE_NAMES.records,
      ...GENERATION_POSTING_STORES,
      GENERATION_STORE_NAMES.versions,
      GENERATION_STORE_NAMES.reviews,
    ]);
    const transaction = this.database.transaction(storeNames, 'readwrite');
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    const reviewsStore = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
    let resolution: ReviewResolution | undefined;

    const proposalRequest = reviewsStore.get([this.generationId, proposalId]);
    proposalRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read review proposal.');
    proposalRequest.onsuccess = () => {
      const proposal = proposalRequest.result;
      if (!proposal || proposal.status !== 'pending_review') {
        abortGenerationTransaction(transaction, 'Review proposal is not pending.');
        return;
      }

      if (typeof proposal.source !== 'string' || !proposal.source ||
        typeof proposal.recordId !== 'string' || !proposal.recordId) {
        abortGenerationTransaction(transaction, 'Review proposal identity is invalid.');
        return;
      }
      const source = proposal.source;
      const recordId = proposal.recordId;
      const currentRequest = recordsStore.get([this.generationId, source, recordId]);
      currentRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read current record.');
      currentRequest.onsuccess = () => {
        const current = currentRequest.result;
        const originalSnapshot = generationRecordSnapshot(proposal.originalRecord);
        if (!current ||
          JSON.stringify(generationRecordSnapshot(current)) !== JSON.stringify(originalSnapshot)) {
          reviewsStore.put({ ...proposal, status: 'stale', reviewedAt });
          resolution = { status: 'stale' };
          return;
        }

        const proposed = proposal.proposedRecord;
        if (!proposed || typeof proposed !== 'object' || Array.isArray(proposed) ||
          proposed.source !== undefined && proposed.source !== source ||
          proposed.id !== undefined && proposed.id !== recordId) {
          abortGenerationTransaction(transaction, 'Proposed record payload is invalid.');
          return;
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
            generationId: this.generationId,
          },
        );
        const versionsRequest = versionsStore.index('generationRecord')
          .getAll([this.generationId, source, recordId]);
        versionsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read versions during proposal acceptance.');
        versionsRequest.onsuccess = () => {
          const versions = versionsRequest.result;
          const currentSnapshot = generationRecordSnapshot(current);
          const nextSnapshot = generationRecordSnapshot(acceptedRecord);
          const currentSignature = JSON.stringify(currentSnapshot);
          const nextSignature = JSON.stringify(nextSnapshot);
          let baseVersion = versions.find((version: GenerationVersionRecord) =>
            version.versionId === proposal.basedOnVersionId &&
            JSON.stringify(generationRecordSnapshot(version.content)) === currentSignature
          ) || versions.find((version: GenerationVersionRecord) =>
            JSON.stringify(generationRecordSnapshot(version.content)) === currentSignature
          );

          if (!baseVersion) {
            baseVersion = {
              generationId: this.generationId,
              source,
              recordId,
              versionId: createUniqueId(),
              content: currentSnapshot as GenerationKnowledgeRecord,
              createdAt: typeof current.createdAt === 'string' ? current.createdAt : reviewedAt,
              recordedAt: getNextMonotonicVersionTimestamp(versions, reviewedAt),
              status: 'superseded',
            };
            versionsStore.add(baseVersion);
            versions.push(baseVersion);
          }

          if (currentSignature !== nextSignature) {
            for (const version of versions) {
              if (version.status === 'active') {
                versionsStore.put({ ...version, status: 'superseded' });
              }
            }

            versionsStore.add({
              generationId: this.generationId,
              source,
              recordId,
              versionId: createUniqueId(),
              content: nextSnapshot,
              createdAt: typeof acceptedRecord.createdAt === 'string'
                ? acceptedRecord.createdAt
                : reviewedAt,
              recordedAt: getNextMonotonicVersionTimestamp(versions, reviewedAt),
              status: 'active',
              basedOnVersionId: baseVersion.versionId,
            });
          }

          recordsStore.put(acceptedRecord);
          const recordKey = getGenerationRecordIndexKey({
            generationId: this.generationId,
            source,
            recordId,
          });
          for (const storeName of GENERATION_POSTING_STORES) {
            const postingStore = transaction.objectStore(storeName);
            const oldRows = postingStore.index('record')
              .getAll(IDBKeyRange.only(recordKey));
            oldRows.onerror = () => abortGenerationTransaction(transaction, 'Failed to update postings during proposal acceptance.');
            oldRows.onsuccess = () => {
              for (const row of oldRows.result) postingStore.delete(row.key);
              const rows = buildGenerationIndexRows(acceptedRecord, {
                generationId: this.generationId,
              })[storeName];
              for (const row of rows) postingStore.put(row);
            };
          }

          reviewsStore.put({ ...proposal, status: 'accepted', reviewedAt });
          resolution = { status: 'accepted', record: acceptedRecord };
        };
      };
    };

    await completed;
    return resolution as ReviewResolution;
  }

  async rebuildPretrainedEmbeddingIndex({
    batchSize = 32,
    onProgress,
  }: RebuildPretrainedEmbeddingOptions = {}): Promise<{
    processed: number;
    total: number;
    skipped: number;
    usearchIndexed: number;
  }> {
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 128) {
      throw new RangeError('batchSize must be between 1 and 128.');
    }
    await this._assertWriteBarrierClear();
    const usearchCacheKey = `${this.database.name || 'demi'}:${this.generationId}`;
    const previousUsearch = pretrainedUsearchIndexCache.get(usearchCacheKey);
    previousUsearch?.index.dispose();
    pretrainedUsearchIndexCache.delete(usearchCacheKey);
    let usearchIndex: UsearchVectorIndex | null = null;
    let usearchKey = 1;
    const usearchKeyToRecord = new Map<number, { id: string; source: string }>();
    try {
      usearchIndex = await UsearchVectorIndex.create(PRETRAINED_EMBEDDING_DIMENSIONS);
    } catch (error) {
      // USearch is an acceleration layer; the persisted posting index remains the fallback.
      console.warn('Demi: USearch WASM unavailable during embedding rebuild; keeping IndexedDB vector postings.', error);
    }
    const total = await this.countRecords();
    if (usearchIndex && total > 0) {
      try {
        usearchIndex.reserve(total);
      } catch (error) {
        console.warn('Demi: USearch capacity reservation failed; keeping IndexedDB vector postings.', error);
        usearchIndex.dispose();
        usearchIndex = null;
        usearchKeyToRecord.clear();
      }
    }
    let processed = 0;
    let skipped = 0;

    for (const source of KNOWLEDGE_SOURCES) {
      let afterId = null;
      while (true) {
        const page = await this.getPage({
          source,
          afterId,
          limit: Math.min(batchSize, 200),
          approvedOnly: false,
        });
        if (!page.records.length) break;
        const vectors = await embedTextsPretrained(page.records.map(getRecordEmbeddingInput));
        if (!vectors) {
          throw new Error('Pretrained embedding model is not available in the browser cache.');
        }

        const writeTx = this.database.transaction(
          this._writeStores([
            GENERATION_STORE_NAMES.records,
            GENERATION_STORE_NAMES.pretrainedVectors,
          ]),
          'readwrite',
          { durability: 'relaxed' },
        );
        const writeDone = generationTransactionResult(writeTx);
        this._guardWrite(writeTx);
        const recordsStore = writeTx.objectStore(GENERATION_STORE_NAMES.records);
        const postingStore = writeTx.objectStore(GENERATION_STORE_NAMES.pretrainedVectors);
        const pendingUsearchAdds: Array<{
          snapshot: GenerationKnowledgeRecord;
          vector: Float32Array;
        }> = [];

        for (let index = 0; index < page.records.length; index += 1) {
          const snapshot = page.records[index];
          const embeddingFields = {
            pretrainedEmbedding: quantizePretrainedEmbedding(vectors[index]),
            pretrainedVectorKeys: pretrainedEmbeddingKeys(vectors[index]),
            pretrainedEmbeddingVersion: PRETRAINED_EMBEDDING_VERSION,
          };
          const currentRequest = recordsStore.get([this.generationId, snapshot.source, snapshot.id]);
          currentRequest.onerror = () => abortGenerationTransaction(writeTx, 'Failed to re-read record during embedding rebuild.');
          currentRequest.onsuccess = () => {
            const updated = mergePretrainedEmbeddingSnapshot(
              currentRequest.result,
              snapshot,
              embeddingFields,
            );
            if (!updated) {
              skipped += 1;
              return;
            }
            recordsStore.put(updated);
            if (usearchIndex) pendingUsearchAdds.push({ snapshot, vector: vectors[index] });
            const recordKey = getGenerationRecordIndexKey({
              generationId: this.generationId,
              source: snapshot.source,
              recordId: snapshot.id,
            });
            const oldRows = postingStore.index('record').getAll(IDBKeyRange.only(recordKey));
            oldRows.onerror = () => abortGenerationTransaction(writeTx, 'Failed to update pretrained vector postings.');
            oldRows.onsuccess = () => {
              for (const row of oldRows.result) postingStore.delete(row.key);
              const nextRows = buildGenerationIndexRows(updated, {
                generationId: this.generationId,
              })[GENERATION_STORE_NAMES.pretrainedVectors];
              for (const row of nextRows) postingStore.put(row);
            };
            processed += 1;
          };
        }
        await writeDone;
        if (usearchIndex) {
          for (const item of pendingUsearchAdds) {
            try {
              const key = usearchKey++;
              usearchIndex.add(key, item.vector);
              usearchKeyToRecord.set(key, { id: item.snapshot.id, source: item.snapshot.source });
            } catch (error) {
              console.warn('Demi: USearch HNSW insertion failed; using IndexedDB vector postings.', error);
              usearchIndex.dispose();
              usearchIndex = null;
              usearchKeyToRecord.clear();
              break;
            }
          }
        }
        afterId = page.nextCursor;
        if (typeof onProgress === 'function') onProgress({ processed, total, skipped });
        if (!page.hasMore || !afterId) break;
      }
    }
    if (usearchIndex && usearchIndex.size > 0) {
      pretrainedUsearchIndexCache.set(usearchCacheKey, {
        index: usearchIndex,
        keyToRecord: usearchKeyToRecord,
        generationId: this.generationId,
        indexed: usearchIndex.size,
      });
    } else {
      usearchIndex?.dispose();
    }
    return { processed, total, skipped, usearchIndexed: usearchIndex?.size || 0 };
  }

  async clearPretrainedEmbeddingIndex({
    batchSize = 250,
    onProgress,
  }: ClearPretrainedEmbeddingOptions = {}): Promise<{ processed: number; total: number }> {
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
      throw new RangeError('batchSize must be between 1 and 1000.');
    }
    await this._assertWriteBarrierClear();
    const usearchCacheKey = `${this.database.name || 'demi'}:${this.generationId}`;
    const cachedUsearch = pretrainedUsearchIndexCache.get(usearchCacheKey);
    cachedUsearch?.index.dispose();
    pretrainedUsearchIndexCache.delete(usearchCacheKey);
    const total = await this.countRecords();
    if (this._hasMetadataStore()) {
      await this.setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });
    }
    let processed = 0;

    for (const source of KNOWLEDGE_SOURCES) {
      let afterId = null;
      while (true) {
        const page = await this.getPage({
          source,
          afterId,
          limit: Math.min(batchSize, 200),
          approvedOnly: false,
        });
        if (!page.records.length) break;
        const writeTx = this.database.transaction(
          this._writeStores([
            GENERATION_STORE_NAMES.records,
            GENERATION_STORE_NAMES.pretrainedVectors,
          ]),
          'readwrite',
          { durability: 'relaxed' },
        );
        const writeDone = generationTransactionResult(writeTx);
        this._guardWrite(writeTx);
        const recordsStore = writeTx.objectStore(GENERATION_STORE_NAMES.records);
        const postingStore = writeTx.objectStore(GENERATION_STORE_NAMES.pretrainedVectors);

        for (const snapshot of page.records) {
          const currentRequest = recordsStore.get([this.generationId, snapshot.source, snapshot.id]);
          currentRequest.onerror = () => abortGenerationTransaction(writeTx, 'Failed to re-read record during embedding clear.');
          currentRequest.onsuccess = () => {
            const current = currentRequest.result;
            if (!current) return;
            delete current.pretrainedEmbedding;
            delete current.pretrainedVectorKeys;
            delete current.pretrainedEmbeddingVersion;
            recordsStore.put(current);
            const recordKey = getGenerationRecordIndexKey({
              generationId: this.generationId,
              source: snapshot.source,
              recordId: snapshot.id,
            });
            const oldRows = postingStore.index('record').getAll(IDBKeyRange.only(recordKey));
            oldRows.onerror = () => abortGenerationTransaction(writeTx, 'Failed to delete pretrained vector postings.');
            oldRows.onsuccess = () => {
              for (const row of oldRows.result) postingStore.delete(row.key);
            };
          };
        }
        await writeDone;
        processed += page.records.length;
        afterId = page.nextCursor;
        if (typeof onProgress === 'function') onProgress({ processed, total });
        if (!page.hasMore || !afterId) break;
      }
    }
    if (this._hasMetadataStore()) {
      const metaTx = this.database.transaction(this.metadataStore, 'readwrite');
      const metaDone = generationTransactionResult(metaTx);
      metaTx.objectStore(this.metadataStore).delete('pretrained-embedding-v1');
      await metaDone;
    }
    return { processed, total };
  }

  // Compatibility surface matching the public knowledgeDatabase.js API.
  // These aliases keep callers independent from the generation-specific method names.

  async putKnowledgeRecords(records: unknown, options: PutRecordsOptions = {}) {
    const source = options.source || 'pack';
    return this.putRecords(records, { ...options, source });
  }

  async putKnowledgeRecord(
    record: KnowledgeRecordInput,
    { source = 'learned' }: { source?: string } = {},
  ) {
    return this.putRecord(record, { source });
  }

  async getKnowledgeRecordsByIds(
    ids: unknown,
    { source = 'learned' }: { source?: string } = {},
  ) {
    return this.getRecordsByIds(ids, { source });
  }

  async deleteKnowledgeRecord(
    id: string,
    { source = 'learned' }: { source?: string } = {},
  ) {
    return this.deleteRecord(source, id);
  }

  async replaceKnowledgeSource(
    source: string,
    records: unknown,
    options: { prenormalized?: boolean } = {},
  ) {
    return this.replaceSource(source, records, options);
  }

  async replaceKnowledgePack(
    packId: string,
    records: unknown,
    options: { prenormalized?: boolean } = {},
  ) {
    return this.replacePack(packId, records, options);
  }

  async removeKnowledgePack(packId: string) {
    return this.removePack(packId);
  }

  async getKnowledgeVersions(
    recordId: string,
    { source = 'learned' }: { source?: string } = {},
  ) {
    return this.getVersions(source, recordId);
  }

  async getKnowledgeVersionPage(
    options: { afterKey?: string[] | null; limit?: number } = {},
  ) {
    return this.getVersionPage(options);
  }

  async getKnowledgeReviewPage(
    options: { afterId?: string | null; limit?: number } = {},
  ) {
    return this.getReviewPage(options);
  }

  async getKnowledgeReviewProposals({ status = 'pending_review' }: { status?: string } = {}) {
    return this.getReviewProposals({ status });
  }

  async mergeKnowledgeHistory(history: KnowledgeHistoryInput = {}) {
    return this.mergeHistory(history);
  }

  async createKnowledgeReviewProposal(options: CreateReviewProposalOptions) {
    return this.createReviewProposal(options);
  }

  async resolveKnowledgeReviewProposal(
    proposalId: string,
    decision: string,
  ): Promise<ReviewResolution | { status: 'rejected' }> {
    if (decision === 'accept') return this.acceptReviewProposal(proposalId);
    if (decision === 'reject') {
      await this.updateReviewStatus(proposalId, 'rejected');
      return { status: 'rejected' };
    }
    throw new TypeError('Review decision must be accept or reject.');
  }

  async searchKnowledgeCandidates(query: string, options: CandidateSearchOptions = {}) {
    return this.searchCandidates(query, options);
  }

  async searchKnowledgeHybridCandidates(query: string, options: HybridSearchOptions = {}) {
    return this.searchHybridCandidates(query, options);
  }

  async searchKnowledgeVectors(
    query: string,
    options: VectorSearchOptions = {},
  ): Promise<KnowledgeSearchResult[]> {
    const pretrained = await this.searchPretrainedKnowledgeVectors(query, options);
    if (pretrained?.length) return pretrained;
    return this.searchVectors(query, options);
  }

  async searchPretrainedKnowledgeVectors(
    query: string,
    options: VectorSearchOptions = {},
  ): Promise<KnowledgeSearchResult[] | null> {
    try {
      const metadata = await this.getKnowledgeMetadata('pretrained-embedding-v1')
        .catch(() => null) as PretrainedEmbeddingMetadata | null;
      if (!metadata?.ready) return null;
      const [queryVector] = (await embedTextsPretrained([query])) || [];
      if (!queryVector) return null;
      return await this.searchPretrainedVectors(queryVector, options);
    } catch {
      return null;
    }
  }

  async getKnowledgePage(options: GetPageOptions = {}) {
    return this.getPage(options);
  }

  async listKnowledgeRecords(options: ListRecordsOptions = {}) {
    return this.listRecords(options);
  }

  /** @param {'bundled' | 'custom' | 'learned' | 'pack' | null} [source] */
  async countKnowledgeRecords(source: string | null = null) {
    return this.countRecords(source);
  }

  async updateReviewStatus(
    proposalId: string,
    status: string,
    { reviewedAt = new Date().toISOString() }: { reviewedAt?: string } = {},
  ): Promise<GenerationReviewProposal> {
    requireNonEmptyString(proposalId, 'proposalId');
    if (!['accepted', 'rejected', 'stale'].includes(status)) {
      throw new TypeError('Review status must be accepted, rejected, or stale.');
    }
    requireNonEmptyString(reviewedAt, 'reviewedAt');
    if (!Number.isFinite(Date.parse(reviewedAt))) {
      throw new TypeError('reviewedAt must be a valid date string.');
    }
    const transaction = this.database.transaction(
      this._writeStores([GENERATION_STORE_NAMES.reviews]),
      'readwrite',
    );
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
    const request = store.get([this.generationId, proposalId]);
    let updated: GenerationReviewProposal | undefined;
    request.onerror = () => abortGenerationTransaction(transaction, 'Failed to load review proposal.');
    request.onsuccess = () => {
      const proposal = request.result;
      if (!proposal || proposal.status !== 'pending_review') {
        abortGenerationTransaction(transaction, 'Review proposal is not pending.');
        return;
      }
      updated = { ...proposal, status, reviewedAt };
      store.put(updated);
    };
    await completed;
    return updated as GenerationReviewProposal;
  }

}
