import { normalizeSearchText, normalizeText } from '../../utils/textNormalization.js';
import {
  acquireLegacyKnowledgeWriteBarrier,
  checkStorageQuotaForBytes,
  GENERATION_CLEANUP_PREFIX,
  GENERATION_CUTOVER_KEY,
  GENERATION_JOURNAL_PREFIX,
  GENERATION_MIGRATION_PREFIX,
  getLegacyKnowledgeWriteRevision,
  isReservedKnowledgeMetadataKey,
  LEGACY_KNOWLEDGE_DUAL_WRITE_KEY,
  releaseLegacyKnowledgeWriteBarrier,
  renewLegacyKnowledgeWriteBarrier,
} from './legacyKnowledgeWriteBarrier.js';
import {
  cosineSimilarity,
  embedTextOffline,
  getOfflineVectorKeys,
} from '../../engines/retrieval/offlineEmbedding.js';
import {
  PRETRAINED_EMBEDDING_DIMENSIONS,
  cosineQuantizedEmbedding,
  pretrainedEmbeddingKeys,
} from '../../engines/retrieval/pretrainedEmbeddingMath.js';

/**
 * Generation-scoped IndexedDB storage, indexing, migration, and lifecycle layer.
 *
 * The physical stores are added by the v15 upgrade while v13 stores remain intact.
 * Application routing is opt-in through the durable cutover metadata flag; keep
 * legacy storage as the default until browser parity and recovery acceptance pass.
 */

const INDEX_FIELDS = Object.freeze({
  tokens: 'knowledgeTokenLookup',
  aliases: 'knowledgeAliasLookup',
  vectorKeys: 'knowledgeVectorLookup',
  pretrainedVectorKeys: 'knowledgePretrainedVectorLookup',
});

export function normalizeGenerationRecord(record, source, fallbackId) {
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('Knowledge record must be an object.');
  }
  if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Invalid knowledge source: ${source}.`);
  }

  const rawId = typeof (record.id ?? fallbackId) === 'string'
    ? (record.id ?? fallbackId).trim()
    : '';
  if (!rawId) {
    throw new Error('Knowledge record ID must contain 1–160 characters.');
  }
  const packId = source === 'pack' && typeof record.packId === 'string'
    ? record.packId
    : null;
  const packPrefix = packId ? `${packId}:` : '';
  const id = source === 'pack' && packId
    ? (rawId.startsWith(packPrefix) ? rawId : `${packId}:${rawId}`)
    : rawId;
  if (!id || id.length > 160) {
    throw new Error('Knowledge record ID must contain 1–160 characters.');
  }
  const question = typeof record.question === 'string' && record.question.trim()
    ? record.question.trim()
    : (typeof record.title === 'string' && record.title.trim()
      ? record.title.trim()
      : (Array.isArray(record.keywords) ? record.keywords.join(' ').trim() : ''));
  const answer = typeof record.answer === 'string'
    ? record.answer.trim()
    : (typeof record.content === 'string' ? record.content.trim() : '');
  if (!question || question.length > 5000) {
    throw new Error(`Knowledge record "${id}" requires a question up to 5,000 characters.`);
  }
  if (!answer || answer.length > 100000) {
    throw new Error(`Knowledge record "${id}" requires an answer up to 100,000 characters.`);
  }

  const aliases = uniqueStrings([
    ...(Array.isArray(record.aliases) ? record.aliases : []),
    ...(Array.isArray(record.keywords) ? record.keywords : []),
  ], 100);
  const normalizedQuestion = normalizeText(question);
  const normalizedAliases = uniqueStrings(
    aliases.map(normalizeText).filter((value) => value && value !== normalizedQuestion),
    100
  );
  const tokenText = [
    question,
    answer,
    ...aliases,
    record.title || '',
    ...(Array.isArray(record.tags) ? record.tags : []),
  ].join(' ');
  const tokens = uniqueStrings([
    ...normalizeText(tokenText).split(' '),
    ...normalizeSearchText(tokenText).split(' '),
  ].filter(Boolean), 160);

  return {
    ...record,
    id,
    source,
    packId,
    question,
    answer,
    aliases,
    keywords: uniqueStrings(record.keywords || aliases, 100),
    normalizedQuestion,
    normalizedAliases,
    tokens,
    sourceTokenIds: tokens.map((token) =>
      `${source}|${token}|${encodeURIComponent(id)}`
    ),
    vectorKeys: getOfflineVectorKeys([
      question,
      answer,
      ...aliases,
    ].join(' ')),
    ...(Array.isArray(record.pretrainedVectorKeys)
      ? { pretrainedVectorKeys: uniqueStrings(record.pretrainedVectorKeys) }
      : {}),
    ...(record.pretrainedEmbedding ? { pretrainedEmbedding: record.pretrainedEmbedding } : {}),
    locale: typeof record.locale === 'string' ? record.locale : 'vi',
    categoryId: typeof record.categoryId === 'string'
      ? record.categoryId
      : (typeof record.category === 'string' ? record.category : 'general'),
    status: record.status === undefined || record.status === 'approved' || record.status === 'published'
      ? 'approved'
      : 'pending',
    trustLevel: ['user_provided', 'curated', 'source_verified'].includes(record.trustLevel)
      ? record.trustLevel
      : 'user_provided',
    updatedAt: typeof record.updatedAt === 'string'
      ? record.updatedAt
      : new Date().toISOString(),
  };
}

function requireNonEmptyString(value, field) {
  if (typeof value !== 'string' || value.length === 0) {
    throw new TypeError(`${field} must be a non-empty string.`);
  }
  return value;
}

function uniqueStrings(values, maxItems = Infinity) {
  if (!Array.isArray(values)) return [];
  return [...new Set(values
    .filter((value) => typeof value === 'string')
    .map((value) => value.trim())
    .filter(Boolean))].slice(0, maxItems);
}

/**
 * Builds deterministic rows for the generation-owned inverted stores.
 *
 * Compound array keys preserve arbitrary Unicode and delimiter characters
 * without lossy string concatenation or URI-encoding conventions. Each store
 * also needs a non-unique `record` index on `recordKey` so updates can remove
 * all old postings for one record without scanning the whole generation.
 */
export function buildGenerationIndexRows(record, { generationId } = {}) {
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('record must be an object.');
  }

  const generation = requireNonEmptyString(generationId, 'generationId');
  const source = requireNonEmptyString(record.source, 'record.source');
  const recordId = requireNonEmptyString(record.id, 'record.id');

  const values = {
    tokens: uniqueStrings(record.tokens),
    aliases: uniqueStrings(record.normalizedAliases),
    vectorKeys: uniqueStrings(record.vectorKeys),
    pretrainedVectorKeys: uniqueStrings(record.pretrainedVectorKeys),
  };

  return Object.fromEntries(Object.entries(INDEX_FIELDS).map(([field, store]) => [
    store,
    values[field].map((value) => ({
      generationId: generation,
      value,
      source,
      recordId,
      key: [generation, value, source, recordId],
      recordKey: [generation, source, recordId],
    })),
  ]));
}

/**
 * Returns the exact key for the secondary `record` index used to delete all
 * derived rows for one record. Each inverted store must create that index on
 * `recordKey`; callers delete by IDBKeyRange.only(prefix) in the same
 * read-write transaction as canonical record replacement/deletion.
 */
export function getGenerationRecordIndexKey({ generationId, source, recordId } = {}) {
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
export const GENERATION_WRITE_BARRIER_KEY = 'knowledge:generation-write-barrier';

export async function acquireGenerationWriteBarrier(database, { leaseMs = 60 * 60 * 1000 } = {}) {
  if (!Number.isInteger(leaseMs) || leaseMs < 30_000 || leaseMs > 60 * 60 * 1000) {
    throw new RangeError('Generation write barrier lease must be between 30 seconds and one hour.');
  }
  const ownerId = globalThis.crypto?.randomUUID?.() ||
    `generation-barrier-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  const transaction = database.transaction('metadata', 'readwrite');
  const completed = generationTransactionResult(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(GENERATION_WRITE_BARRIER_KEY);
  request.onsuccess = () => {
    const current = request.result?.value;
    if (current && (!Number.isFinite(current.expiresAt) || current.expiresAt > Date.now())) {
      abortGenerationTransaction(transaction, 'Another generation restore already holds the write barrier.');
      return;
    }
    const acquiredAt = Date.now();
    store.put({
      key: GENERATION_WRITE_BARRIER_KEY,
      value: { ownerId, acquiredAt, renewedAt: acquiredAt, expiresAt: acquiredAt + leaseMs },
      updatedAt: new Date(acquiredAt).toISOString(),
    });
  };
  request.onerror = () => abortGenerationTransaction(transaction, 'Could not acquire the generation write barrier.');
  await completed;
  return { ownerId, leaseMs };
}

export async function renewGenerationWriteBarrier(database, token) {
  if (!token?.ownerId || !Number.isInteger(token.leaseMs)) {
    throw new TypeError('A valid generation write barrier token is required.');
  }
  const transaction = database.transaction('metadata', 'readwrite');
  const completed = generationTransactionResult(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(GENERATION_WRITE_BARRIER_KEY);
  request.onsuccess = () => {
    const current = request.result?.value;
    if (!current || current.ownerId !== token.ownerId || current.expiresAt <= Date.now()) {
      abortGenerationTransaction(transaction, 'Generation write barrier ownership was lost.');
      return;
    }
    const renewedAt = Date.now();
    store.put({
      key: GENERATION_WRITE_BARRIER_KEY,
      value: { ...current, renewedAt, expiresAt: renewedAt + token.leaseMs },
      updatedAt: new Date(renewedAt).toISOString(),
    });
  };
  request.onerror = () => abortGenerationTransaction(transaction, 'Could not renew the generation write barrier.');
  await completed;
  return true;
}

export async function releaseGenerationWriteBarrier(database, token) {
  if (!token?.ownerId) return false;
  const transaction = database.transaction('metadata', 'readwrite');
  const completed = generationTransactionResult(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(GENERATION_WRITE_BARRIER_KEY);
  request.onsuccess = () => {
    if (request.result?.value?.ownerId === token.ownerId) store.delete(GENERATION_WRITE_BARRIER_KEY);
  };
  request.onerror = () => abortGenerationTransaction(transaction, 'Could not release the generation write barrier.');
  await completed;
  return true;
}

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

const GENERATION_STORE_DEFINITIONS = Object.freeze([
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
    [GENERATION_STORE_NAMES.tokens, 'token'],
    [GENERATION_STORE_NAMES.aliases, 'alias'],
    [GENERATION_STORE_NAMES.vectors, 'vectorKey'],
    [GENERATION_STORE_NAMES.pretrainedVectors, 'pretrainedVectorKey'],
  ].map(([name, valueField]) => ({
    name,
    keyPath: ['generationId', 'value', 'source', 'recordId'],
    indexes: [
      ['generationValue', ['generationId', 'value']],
      ['generationValueSource', ['generationId', 'value', 'source']],
      ['generationValueSourceRecord', ['generationId', 'value', 'source', 'recordId']],
      ['record', 'recordKey'],
    ],
    valueField,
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
export function createGenerationStores({ database, transaction } = {}) {
  if (!database?.objectStoreNames || typeof database.createObjectStore !== 'function') {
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

    for (const [indexName, keyPath] of definition.indexes) {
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


function generationTransactionResult(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(
      transaction.__generationError || transaction.error || new Error('Generation IndexedDB transaction aborted.')
    );
    transaction.onerror = () => reject(
      transaction.__generationError || transaction.error || new Error('Generation IndexedDB transaction failed.')
    );
  });
}

function abortGenerationTransaction(transaction, message, code = null) {
  if (!transaction.__generationError) {
    const error = new Error(message);
    if (code) error.code = code;
    transaction.__generationError = error;
  }
  try {
    transaction.abort();
  } catch (error) {
    if (error?.name !== 'InvalidStateError') throw error;
  }
}

function generationRequestResult(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(
      request.error || new Error('Generation IndexedDB request failed.')
    );
  });
}

async function generationSha256(value) {
  if (!globalThis.crypto?.subtle) {
    throw new Error('Web Crypto API is required to verify a generation checksum.');
  }
  const digest = await globalThis.crypto.subtle.digest(
    'SHA-256',
    new TextEncoder().encode(value),
  );
  return [...new Uint8Array(digest)]
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

const GENERATION_CHECKSUM_BATCH_SIZE = 500;

async function calculateGenerationSnapshotChecksum(database, generationId, { onBatch } = {}) {
  const batchSize = GENERATION_CHECKSUM_BATCH_SIZE;
  const stores = [
    GENERATION_STORE_NAMES.records,
    GENERATION_STORE_NAMES.tokens,
    GENERATION_STORE_NAMES.aliases,
    GENERATION_STORE_NAMES.vectors,
    GENERATION_STORE_NAMES.pretrainedVectors,
    GENERATION_STORE_NAMES.versions,
    GENERATION_STORE_NAMES.reviews,
  ];
  let chain = '0'.repeat(64);

  for (const storeName of stores) {
    let afterKey = null;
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
      const range = afterKey === null
        ? generationStoreRange(storeName, generationId)
        : IDBKeyRange.bound(afterKey, upperKey, true, false);
      const [rows, keys] = await Promise.all([
        generationRequestResult(store.getAll(range, batchSize)),
        generationRequestResult(store.getAllKeys(range, batchSize)),
      ]);
      await completed;
      if (!rows.length) break;

      const payload = JSON.stringify(rows.map(canonicalizeGenerationValue));
      chain = await generationSha256(
        `${chain}:${storeName}:${pageIndex}:${rows.length}:${payload}`
      );
      afterKey = keys.at(-1);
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
function guardGenerationWritable(transaction, generationId, {
  allowActiveWrites = false,
  expectedPointerRevision = null,
  metadataStore = 'metadata',
  bypassGenerationWriteBarrier = false,
} = {}) {
  const request = transaction.objectStore(GENERATION_STORE_NAMES.manifests).get(generationId);
  request.onerror = () => abortGenerationTransaction(transaction, 'Failed to verify generation manifest.');
  request.onsuccess = () => {
    const manifest = request.result;
    if (!bypassGenerationWriteBarrier && transaction.objectStoreNames.contains(metadataStore)) {
      const barrierRequest = transaction.objectStore(metadataStore).get(GENERATION_WRITE_BARRIER_KEY);
      barrierRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to verify generation write barrier.');
      barrierRequest.onsuccess = () => {
        const barrier = barrierRequest.result?.value;
        if (barrier && (!Number.isFinite(barrier.expiresAt) || barrier.expiresAt > Date.now())) {
          abortGenerationTransaction(transaction, 'Generation knowledge writes are paused for an atomic restore.');
        }
      };
    }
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
    const pointerRequest = transaction.objectStore(metadataStore).get(GENERATION_ACTIVE_POINTER_KEY);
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
}

function guardGenerationReadSnapshot(transaction, {
  metadataStore = 'metadata',
  generationId,
  expectedPointerRevision = null,
} = {}) {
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

function getGenerationEmbeddingInput(record) {
  return [
    record.question || '',
    record.answer || '',
    ...(Array.isArray(record.aliases) ? record.aliases : []),
    ...(Array.isArray(record.keywords) ? record.keywords : []),
  ].join(' ');
}

function mergeGenerationPretrainedEmbedding(current, snapshot, embeddingFields) {
  if (!current || !snapshot ||
    getGenerationEmbeddingInput(current) !== getGenerationEmbeddingInput(snapshot)) {
    return null;
  }
  return { ...current, ...embeddingFields };
}


const GENERATION_DERIVED_FIELDS = new Set([
  'generationId',
  'normalizedQuestion',
  'normalizedAliases',
  'tokens',
  'sourceTokenIds',
  'vectorKeys',
  'pretrainedVector',
  'pretrainedEmbedding',
  'updatedAt',
]);

function canonicalizeGenerationValue(value) {
  if (Array.isArray(value)) return value.map(canonicalizeGenerationValue);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.keys(value).sort()
    .map((key) => [key, canonicalizeGenerationValue(value[key])]));
}

function generationRecordSnapshot(record) {
  if (!record || typeof record !== 'object' || Array.isArray(record)) return record;
  const snapshot = Object.fromEntries(Object.entries(record)
    .filter(([key]) => !GENERATION_DERIVED_FIELDS.has(key)));
  return canonicalizeGenerationValue(snapshot);
}

function generationVersionId() {
  return globalThis.crypto?.randomUUID?.() ||
    `generation-version-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function generationNextVersionTimestamp(versions, now) {
  const latest = versions.reduce((value, version) => {
    const timestamp = Date.parse(version.recordedAt || '');
    return Number.isFinite(timestamp) ? Math.max(value, timestamp) : value;
  }, 0);
  return new Date(Math.max(Date.parse(now), latest + 1)).toISOString();
}

function queueGenerationVersionChange(versionsStore, existingVersions, current, next, source, generationId) {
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
      versionId: generationVersionId(),
      content: currentSnapshot,
      createdAt: typeof current.createdAt === 'string'
        ? current.createdAt
        : (typeof current.updatedAt === 'string' ? current.updatedAt : now),
      recordedAt: generationNextVersionTimestamp(existingVersions, now),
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
      versionId: generationVersionId(),
      content: nextSnapshot,
      createdAt: typeof next.createdAt === 'string'
        ? next.createdAt
        : (typeof next.updatedAt === 'string' ? next.updatedAt : now),
      recordedAt: generationNextVersionTimestamp(existingVersions, now),
      status: 'active',
      ...(baseVersion?.versionId ? { basedOnVersionId: baseVersion.versionId } : {}),
    });
  }
}

const GENERATION_POSTING_STORES = Object.freeze(
  Object.values(GENERATION_INDEX_STORES)
);

export const GENERATION_ACTIVE_POINTER_KEY = 'knowledge:active-generation';

function generationStoreRange(storeName, generationId) {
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
  constructor(database, { metadataStore = 'metadata', batchSize = 500 } = {}) {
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

  async getManifest(generationId) {
    requireNonEmptyString(generationId, 'generationId');
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.manifests, 'readonly');
    const completed = generationTransactionResult(transaction);
    const manifest = await generationRequestResult(
      transaction.objectStore(GENERATION_STORE_NAMES.manifests).get(generationId)
    );
    await completed;
    return manifest || null;
  }

  /** @param {{ generationId: string, parentGenerationId?: string | null, reason?: string, createdAt?: string }} options */
  async createGeneration({
    generationId,
    parentGenerationId = null,
    reason = 'migration',
    createdAt = new Date().toISOString(),
  } = {}) {
    requireNonEmptyString(generationId, 'generationId');
    requireNonEmptyString(reason, 'reason');
    if (parentGenerationId !== null) requireNonEmptyString(parentGenerationId, 'parentGenerationId');
    if (!Number.isFinite(Date.parse(createdAt))) throw new TypeError('createdAt must be a valid date string.');
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.manifests, 'readwrite');
    const completed = generationTransactionResult(transaction);
    const manifest = {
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
   * Copy the legacy v13 stores into an immutable generation using resumable,
   * bounded batches. A durable IndexedDB write barrier fences every legacy
   * mutation transaction across tabs for the complete snapshot and validation.
   *
   * @param {{
   *   generationId: string,
   *   activate?: boolean,
   *   onProgress?: (progress: {
   *     generationId: string,
   *     phase: 'records' | 'versions' | 'reviews',
   *     copied: number,
   *     phaseIndex: number,
   *   }) => void | Promise<void>,
   * }} options
   * @returns {Promise<{
   *   generationId: string,
   *   state: string,
   *   recordCount: number,
   *   versionCount: number,
   *   reviewCount: number,
   *   checksum?: string,
   *   resumed: boolean,
   * }>} 
   */
  async migrateLegacyKnowledgeSnapshot({
    generationId,
    activate = false,
    onProgress,
  } = {}) {
    requireNonEmptyString(generationId, 'generationId');
    if (onProgress !== undefined && typeof onProgress !== 'function') {
      throw new TypeError('onProgress must be a function when provided.');
    }

    const barrier = await acquireLegacyKnowledgeWriteBarrier(this.database);
    const renewBarrier = () => renewLegacyKnowledgeWriteBarrier(this.database, barrier);
    try {
      const legacyStores = [
        'knowledge',
        'knowledgeVersions',
        'knowledgeReviews',
      ];
      for (const storeName of legacyStores) {
        if (!this.database.objectStoreNames.contains(storeName)) {
          throw new Error('Legacy knowledge store is missing: ' + storeName);
        }
      }

      const sourceRevision = await getLegacyKnowledgeWriteRevision(this.database);
      const checkpointKey = 'knowledge:generation-migration:' + generationId;
      const metadataTransaction = this.database.transaction(this.metadataStore, 'readonly');
      const metadataDone = generationTransactionResult(metadataTransaction);
      let checkpointRecord = await generationRequestResult(
        metadataTransaction.objectStore(this.metadataStore).get(checkpointKey)
      );
      await metadataDone;

      const lifecycle = this;
      let manifest = await lifecycle.getManifest(generationId);
      if (manifest && ['building', 'validating'].includes(manifest.state) &&
        checkpointRecord && checkpointRecord.value?.sourceRevision !== sourceRevision) {
        // Writes may resume after a crashed tab's lease expires. A changed source
        // revision invalidates the partial snapshot, so discard it and recopy.
        await lifecycle.deleteGeneration(generationId);
        const reset = this.database.transaction(this.metadataStore, 'readwrite');
        const resetDone = generationTransactionResult(reset);
        reset.objectStore(this.metadataStore).delete(checkpointKey);
        await resetDone;
        checkpointRecord = null;
        manifest = null;
      }
      if (manifest && ['ready', 'active', 'retained'].includes(manifest.state)) {
        let completedState = manifest.state;
        if (activate && completedState === 'ready') {
          await lifecycle.activateGeneration(generationId);
          completedState = 'active';
        }
        if (checkpointRecord) {
          await renewBarrier();
          const cleanup = this.database.transaction(this.metadataStore, 'readwrite');
          const cleanupDone = generationTransactionResult(cleanup);
          cleanup.objectStore(this.metadataStore).delete(checkpointKey);
          await cleanupDone;
        }
        return {
          generationId,
          state: completedState,
          recordCount: manifest.recordCount,
          versionCount: manifest.versionCount,
          reviewCount: manifest.reviewCount,
          checksum: manifest.checksum,
          resumed: Boolean(checkpointRecord),
        };
      }
      if (!manifest) {
        await lifecycle.createGeneration({
          generationId,
          reason: 'legacy-v13-migration',
        });
        // A checkpoint without its generation cannot prove that copied rows
        // still exist. Restart from the first legacy key rather than skipping data.
        checkpointRecord = null;
      } else if (!['building', 'validating'].includes(manifest.state)) {
        throw new Error('Generation is not resumable from state: ' + manifest.state);
      }

      const repository = new GenerationKnowledgeRepository(this.database, generationId);
      const phases = [
        { storeName: 'knowledge', target: 'records' },
        { storeName: 'knowledgeVersions', target: 'versions' },
        { storeName: 'knowledgeReviews', target: 'reviews' },
      ];
      let checkpoint = checkpointRecord?.value;
      if (!checkpoint || checkpoint.generationId !== generationId) {
        checkpoint = { generationId, sourceRevision, phase: 0, afterKey: null, copied: { records: 0, versions: 0, reviews: 0 } };
      }

      const persistCheckpoint = async () => {
        const transaction = this.database.transaction(this.metadataStore, 'readwrite');
        const completed = generationTransactionResult(transaction);
        transaction.objectStore(this.metadataStore).put({
          key: checkpointKey,
          value: checkpoint,
          updatedAt: new Date().toISOString(),
        });
        await completed;
      };

      await persistCheckpoint();
      while (checkpoint.phase < phases.length) {
        await renewBarrier();
        const phase = phases[checkpoint.phase];
        const transaction = this.database.transaction(phase.storeName, 'readonly');
        const completed = generationTransactionResult(transaction);
        const store = transaction.objectStore(phase.storeName);
        const range = checkpoint.afterKey === null
          ? undefined
          : IDBKeyRange.lowerBound(checkpoint.afterKey, true);
        const [rows, keys] = await Promise.all([
          generationRequestResult(store.getAll(range, this.batchSize)),
          generationRequestResult(store.getAllKeys(range, this.batchSize)),
        ]);
        await completed;

        if (!rows.length) {
          checkpoint.phase += 1;
          checkpoint.afterKey = null;
          await persistCheckpoint();
          continue;
        }

        if (phase.target === 'records') {
          await repository.putRecords(rows);
        } else if (phase.target === 'versions') {
          await repository.putVersions(rows);
        } else {
          await repository.putReviewProposals(rows);
        }

        checkpoint.afterKey = keys.at(-1);
        checkpoint.copied[phase.target] += rows.length;
        await persistCheckpoint();
        await onProgress?.({
          generationId,
          phase: phase.target,
          copied: checkpoint.copied[phase.target],
          phaseIndex: checkpoint.phase,
        });
      }

      await renewBarrier();
      const legacyCountTransaction = this.database.transaction(legacyStores, 'readonly');
      const countDone = generationTransactionResult(legacyCountTransaction);
      const legacyKnowledge = legacyCountTransaction.objectStore('knowledge');
      const legacyVersions = legacyCountTransaction.objectStore('knowledgeVersions');
      const legacyReviews = legacyCountTransaction.objectStore('knowledgeReviews');
      const sources = ['bundled', 'custom', 'learned', 'pack'];
      const [expectedRecordCount, expectedVersionCount, expectedReviewCount, ...sourceCountsList] =
        await Promise.all([
          generationRequestResult(legacyKnowledge.count()),
          generationRequestResult(legacyVersions.count()),
          generationRequestResult(legacyReviews.count()),
          ...sources.map((source) => generationRequestResult(
            legacyKnowledge.index('source').count(source)
          )),
        ]);
      await countDone;

      const ready = await lifecycle.markGenerationReady(generationId, {
        expectedRecordCount,
        expectedVersionCount,
        expectedReviewCount,
        sourceCounts: Object.fromEntries(sources.map((source, index) => [
          source,
          sourceCountsList[index],
        ])),
        beforeChecksumBatch: renewBarrier,
      });

      const cleanup = this.database.transaction(this.metadataStore, 'readwrite');
      const cleanupDone = generationTransactionResult(cleanup);
      cleanup.objectStore(this.metadataStore).delete(checkpointKey);
      await cleanupDone;

      if (activate) {
        await renewBarrier();
        await lifecycle.activateGeneration(generationId);
      }
      return {
        generationId,
        state: activate ? 'active' : ready.state,
        recordCount: ready.recordCount,
        versionCount: ready.versionCount,
        reviewCount: ready.reviewCount,
        checksum: ready.checksum,
        resumed: Boolean(checkpointRecord),
      };
    } finally {
      await releaseLegacyKnowledgeWriteBarrier(this.database, barrier);
    }
  }

  /**
   * Calculate a stable SHA-256 checksum over a generation's canonical records,
   * inverted indexes, versions, and review proposals using a fixed page size.
   * The fixed page size makes the checksum independent of caller configuration.
   *
   * @param {string} generationId
   */
  async calculateGenerationChecksum(generationId) {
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
  async markGenerationReady(generationId, {
    expectedRecordCount,
    expectedVersionCount,
    expectedReviewCount,
    sourceCounts = {},
    checksum,
    validatedAt = new Date().toISOString(),
    beforeChecksumBatch,
  } = {}) {
    requireNonEmptyString(generationId, 'generationId');
    for (const [name, value] of Object.entries({
      expectedRecordCount, expectedVersionCount, expectedReviewCount,
    })) {
      if (!Number.isInteger(value) || value < 0) {
        throw new RangeError(name + ' must be a non-negative integer.');
      }
    }
    if (checksum !== undefined && (typeof checksum !== 'string' || !/^[a-f0-9]{64}$/i.test(checksum))) {
      throw new TypeError('checksum must be a SHA-256 hex digest when provided.');
    }
    if (!Number.isFinite(Date.parse(validatedAt))) {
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
        freezeStore.put({ ...manifest, state: 'validating', updatedAt: validatedAt });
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
    let readyManifest;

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
      const sources = ['bundled', 'custom', 'learned', 'pack'];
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
          validatedAt,
          updatedAt: validatedAt,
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

  /** @param {{ activatedAt?: string, cutoverConfig?: object, metadataEntries?: Array<{ key: string, value: unknown }>, metadataDeletes?: string[] }} [options] */
  async activateGeneration(generationId, {
    activatedAt = new Date().toISOString(),
    cutoverConfig = null,
    metadataEntries = [],
    metadataDeletes = [],
  } = {}) {
    requireNonEmptyString(generationId, 'generationId');
    if (!Number.isFinite(Date.parse(activatedAt))) throw new TypeError('activatedAt must be a valid date string.');
    if (cutoverConfig && (
      cutoverConfig.mode !== 'generation' ||
      cutoverConfig.activeGenerationId !== generationId
    )) {
      throw new TypeError('cutoverConfig must point to the generation being activated.');
    }
    if (!Array.isArray(metadataEntries) || metadataEntries.some((entry) =>
      !entry || typeof entry.key !== 'string' || !entry.key
    )) {
      throw new TypeError('metadataEntries must contain metadata keys and values.');
    }
    const transaction = this.database.transaction(
      [this.metadataStore, GENERATION_STORE_NAMES.manifests],
      'readwrite'
    );
    const completed = generationTransactionResult(transaction);
    const metadata = transaction.objectStore(this.metadataStore);
    const manifests = transaction.objectStore(GENERATION_STORE_NAMES.manifests);
    let pointer;
    const pointerRequest = metadata.get(GENERATION_ACTIVE_POINTER_KEY);
    const targetRequest = manifests.get(generationId);
    Promise.all([generationRequestResult(pointerRequest), generationRequestResult(targetRequest)])
      .then(([current, target]) => {
        if (!target || target.state !== 'ready') {
          transaction.abort();
          return;
        }
        const revision = Number(current?.revision || 0) + 1;
        if (current?.generationId && current.generationId !== generationId) {
          const previousRequest = manifests.get(current.generationId);
          previousRequest.onsuccess = () => {
            if (previousRequest.result) {
              manifests.put({ ...previousRequest.result, state: 'retained', retainedAt: activatedAt, updatedAt: activatedAt });
            }
          };
        }
        manifests.put({ ...target, state: 'active', activatedAt, updatedAt: activatedAt });
        pointer = { key: GENERATION_ACTIVE_POINTER_KEY, generationId, revision, updatedAt: activatedAt };
        metadata.put(pointer);
        if (cutoverConfig) {
          const nextCutover = {
            mode: 'generation',
            activeGenerationId: generationId,
            dualWriteLegacy: Boolean(cutoverConfig.dualWriteLegacy),
            ...(cutoverConfig.reason ? { reason: cutoverConfig.reason } : {}),
            updatedAt: activatedAt,
          };
          metadata.put({ key: GENERATION_CUTOVER_KEY, value: nextCutover, updatedAt: activatedAt });
        }
        for (const entry of metadataEntries) {
          metadata.put({ key: entry.key, value: entry.value, updatedAt: activatedAt });
        }
        for (const key of metadataDeletes) {
          if (typeof key !== 'string' || !key) throw new TypeError('metadataDeletes must contain non-empty keys.');
          metadata.delete(key);
        }
      })
      .catch(() => transaction.abort());
    await completed;
    if (!pointer) throw new Error('Generation activation was aborted.');
    if (typeof BroadcastChannel !== 'undefined') {
      const channel = new BroadcastChannel('demi-generation');
      channel.postMessage({ type: 'active-generation-changed', ...pointer });
      if (cutoverConfig) {
        channel.postMessage({
          type: 'generation-cutover-changed',
          mode: 'generation',
          activeGenerationId: generationId,
          dualWriteLegacy: Boolean(cutoverConfig.dualWriteLegacy),
          reason: cutoverConfig.reason || null,
          updatedAt: activatedAt,
        });
      }
      channel.close();
    }
    return pointer;
  }

  /** @param {{ rolledBackAt?: string }} [options] */
  async rollbackGeneration(generationId, { rolledBackAt = new Date().toISOString() } = {}) {
    requireNonEmptyString(generationId, 'generationId');
    if (!Number.isFinite(Date.parse(rolledBackAt))) throw new TypeError('rolledBackAt must be a valid date string.');
    const transaction = this.database.transaction(
      [this.metadataStore, GENERATION_STORE_NAMES.manifests],
      'readwrite'
    );
    const completed = generationTransactionResult(transaction);
    const metadata = transaction.objectStore(this.metadataStore);
    const manifests = transaction.objectStore(GENERATION_STORE_NAMES.manifests);
    let pointer;
    const currentRequest = metadata.get(GENERATION_ACTIVE_POINTER_KEY);
    const targetRequest = manifests.get(generationId);
    Promise.all([generationRequestResult(currentRequest), generationRequestResult(targetRequest)])
      .then(([current, target]) => {
        if (!target || target.state !== 'retained' || current?.generationId === generationId) {
          transaction.abort();
          return;
        }
        const revision = Number(current?.revision || 0) + 1;
        if (current?.generationId) {
          const previousRequest = manifests.get(current.generationId);
          previousRequest.onsuccess = () => {
            if (previousRequest.result) {
              manifests.put({ ...previousRequest.result, state: 'retained', retainedAt: rolledBackAt, updatedAt: rolledBackAt });
            }
          };
        }
        manifests.put({ ...target, state: 'active', activatedAt: rolledBackAt, updatedAt: rolledBackAt });
        pointer = { key: GENERATION_ACTIVE_POINTER_KEY, generationId, revision, updatedAt: rolledBackAt };
        metadata.put(pointer);
      })
      .catch(() => transaction.abort());
    await completed;
    if (!pointer) throw new Error('Generation rollback was aborted.');
    if (typeof BroadcastChannel !== 'undefined') {
      const channel = new BroadcastChannel('demi-generation');
      channel.postMessage({ type: 'active-generation-changed', ...pointer, rollback: true });
      channel.close();
    }
    return pointer;
  }

  async getPointer() {
    if (!this.database.objectStoreNames.contains(this.metadataStore)) return null;
    const transaction = this.database.transaction(this.metadataStore, 'readonly');
    const completed = generationTransactionResult(transaction);
    const pointer = await generationRequestResult(
      transaction.objectStore(this.metadataStore).get(GENERATION_ACTIVE_POINTER_KEY)
    );
    await completed;
    return pointer || null;
  }

  async listGenerations() {
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.manifests, 'readonly');
    const completed = generationTransactionResult(transaction);
    const manifests = await generationRequestResult(
      transaction.objectStore(GENERATION_STORE_NAMES.manifests).getAll()
    );
    await completed;
    return manifests.sort((left, right) =>
      String(left.createdAt || '').localeCompare(String(right.createdAt || ''))
    );
  }

  async verifyGenerationIntegrity(generationId, { verifyChecksum = true, beforeChecksumBatch } = {}) {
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
    const sources = ['bundled', 'custom', 'learned', 'pack'];
    const transaction = this.database.transaction([
      GENERATION_STORE_NAMES.records,
      GENERATION_STORE_NAMES.versions,
      GENERATION_STORE_NAMES.reviews,
    ], 'readonly');
    const done = generationTransactionResult(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    const reviewsStore = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
    const counts = await Promise.all([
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
      actualChecksum = await calculateGenerationSnapshotChecksum(this.database, generationId, {
        onBatch: beforeChecksumBatch,
      });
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

  /**
   * Non-blocking dual-write migration using the replayable legacy mutation journal.
   * Holds the write barrier only briefly at startup (to set the high-water anchor)
   * and at final catch-up + verification, allowing tabs to continue writing while
   * bulk copy runs.
   */
  async migrateLegacyWithDualWrite({
    generationId,
    activate = false,
    activateCutover = false,
    dualWriteLegacy = false,
    checkQuota = true,
    onProgress,
  } = {}) {
    requireNonEmptyString(generationId, 'generationId');
    if (onProgress !== undefined && typeof onProgress !== 'function') {
      throw new TypeError('onProgress must be a function when provided.');
    }

    const legacyStores = ['knowledge', 'knowledgeVersions', 'knowledgeReviews'];
    for (const storeName of legacyStores) {
      if (!this.database.objectStoreNames.contains(storeName)) {
        throw new Error('Legacy knowledge store is missing: ' + storeName);
      }
    }

    if (checkQuota) {
      const estimateTx = this.database.transaction(legacyStores, 'readonly');
      const estimateDone = generationTransactionResult(estimateTx);
      const [recCount, verCount, revCount] = await Promise.all([
        generationRequestResult(estimateTx.objectStore('knowledge').count()),
        generationRequestResult(estimateTx.objectStore('knowledgeVersions').count()),
        generationRequestResult(estimateTx.objectStore('knowledgeReviews').count()),
      ]);
      await estimateDone;
      // Approximate per-record footprint with postings + history (~2.5 KB/record).
      await checkStorageQuotaForBytes(recCount * 2560 + verCount * 1024 + revCount * 1024);
    }

    const checkpointKey = `${GENERATION_MIGRATION_PREFIX}${generationId}`;
    const repository = new GenerationKnowledgeRepository(this.database, generationId, {
      metadataStore: this.metadataStore,
    });

    // Phase 1: Establish dual-write anchor under short barrier lease.
    const startBarrier = await acquireLegacyKnowledgeWriteBarrier(this.database);
    let dualWriteStartRevision;
    try {
      const manifest = await this.getManifest(generationId);
      if (manifest && ['ready', 'active', 'retained'].includes(manifest.state)) {
        if (activate && manifest.state === 'ready') {
          await this.activateGeneration(generationId);
        }
        return {
          generationId,
          state: activate ? 'active' : manifest.state,
          recordCount: manifest.recordCount,
          versionCount: manifest.versionCount,
          reviewCount: manifest.reviewCount,
          checksum: manifest.checksum,
          resumed: true,
        };
      }
      dualWriteStartRevision = await getLegacyKnowledgeWriteRevision(this.database);
      if (!manifest) {
        await this.createGeneration({
          generationId,
          reason: 'dual-write-migration',
        });
      } else if (!['building', 'validating'].includes(manifest.state)) {
        throw new Error('Generation is not resumable from state: ' + manifest.state);
      }

      const initTx = this.database.transaction(this.metadataStore, 'readwrite');
      const initDone = generationTransactionResult(initTx);
      const metaStore = initTx.objectStore(this.metadataStore);
      const existingDualWrite = await generationRequestResult(metaStore.get(LEGACY_KNOWLEDGE_DUAL_WRITE_KEY));
      if (!existingDualWrite?.value?.active || existingDualWrite.value.generationId !== generationId) {
        metaStore.put({
          key: LEGACY_KNOWLEDGE_DUAL_WRITE_KEY,
          value: {
            generationId,
            active: true,
            startRevision: dualWriteStartRevision,
            appliedRevision: dualWriteStartRevision,
            startedAt: new Date().toISOString(),
          },
          updatedAt: new Date().toISOString(),
        });
      }
      await initDone;
    } finally {
      await releaseLegacyKnowledgeWriteBarrier(this.database, startBarrier);
    }

    // Phase 2: Resumable unblocked bulk snapshot copy.
    const metaRead = this.database.transaction(this.metadataStore, 'readonly');
    const metaReadDone = generationTransactionResult(metaRead);
    const existingCp = await generationRequestResult(metaRead.objectStore(this.metadataStore).get(checkpointKey));
    const dwRecord = await generationRequestResult(metaRead.objectStore(this.metadataStore).get(LEGACY_KNOWLEDGE_DUAL_WRITE_KEY));
    await metaReadDone;

    let checkpoint = existingCp?.value?.generationId === generationId
      ? existingCp.value
      : {
        generationId,
        phase: 0,
        afterKey: null,
        copied: { records: 0, versions: 0, reviews: 0 },
        appliedRevision: dwRecord?.value?.appliedRevision ?? dualWriteStartRevision,
      };
    const phases = [
      { storeName: 'knowledge', target: 'records' },
      { storeName: 'knowledgeVersions', target: 'versions' },
      { storeName: 'knowledgeReviews', target: 'reviews' },
    ];
    const persistCheckpoint = async () => {
      const tx = this.database.transaction(this.metadataStore, 'readwrite');
      const done = generationTransactionResult(tx);
      tx.objectStore(this.metadataStore).put({
        key: checkpointKey,
        value: checkpoint,
        updatedAt: new Date().toISOString(),
      });
      await done;
    };

    await persistCheckpoint();
    while (checkpoint.phase < phases.length) {
      const phase = phases[checkpoint.phase];
      const tx = this.database.transaction(phase.storeName, 'readonly');
      const done = generationTransactionResult(tx);
      const store = tx.objectStore(phase.storeName);
      const range = checkpoint.afterKey === null
        ? undefined
        : IDBKeyRange.lowerBound(checkpoint.afterKey, true);
      const [rows, keys] = await Promise.all([
        generationRequestResult(store.getAll(range, this.batchSize)),
        generationRequestResult(store.getAllKeys(range, this.batchSize)),
      ]);
      await done;
      if (!rows.length) {
        checkpoint.phase += 1;
        checkpoint.afterKey = null;
        await persistCheckpoint();
        continue;
      }
      if (phase.target === 'records') {
        await repository.putRecords(rows);
      } else if (phase.target === 'versions') {
        await repository.putVersions(rows);
      } else {
        await repository.putReviewProposals(rows);
      }
      checkpoint.afterKey = keys.at(-1);
      checkpoint.copied[phase.target] += rows.length;
      await persistCheckpoint();
      await onProgress?.({
        generationId,
        phase: phase.target,
        copied: checkpoint.copied[phase.target],
        phaseIndex: checkpoint.phase,
      });
    }

    // Phase 3: Short write-barrier fence to drain & replay every journal entry up to high-water revision.
    const finalBarrier = await acquireLegacyKnowledgeWriteBarrier(this.database);
    const renewFinal = () => renewLegacyKnowledgeWriteBarrier(this.database, finalBarrier);
    try {
      const highWaterRevision = await getLegacyKnowledgeWriteRevision(this.database);
      const journalTx = this.database.transaction(this.metadataStore, 'readonly');
      const journalDone = generationTransactionResult(journalTx);
      const journalRange = IDBKeyRange.bound(
        GENERATION_JOURNAL_PREFIX,
        `${GENERATION_JOURNAL_PREFIX}\uffff`,
        false,
        false,
      );
      const journalRows = await generationRequestResult(journalTx.objectStore(this.metadataStore).getAll(journalRange));
      await journalDone;

      const sortedEntries = journalRows
        .map((row) => ({ key: row.key, value: row.value }))
        .filter((item) => item.value && item.value.revision > checkpoint.appliedRevision && item.value.revision <= highWaterRevision)
        .sort((a, b) => a.value.revision - b.value.revision);

      let needsFullReconcile = false;
      for (const { value: entry } of sortedEntries) {
        await renewFinal();
        if (entry.op === 'untracked_legacy_tx' || entry.op === 'commitRestore' || entry.op === 'rebuildEmbedding' || entry.op === 'clearEmbedding') {
          needsFullReconcile = true;
          break;
        }
        await this._replayJournalEntry(repository, entry);
        checkpoint.appliedRevision = entry.revision;
      }

      if (needsFullReconcile || sortedEntries.length > 0) {
        await renewFinal();
        if (needsFullReconcile) {
          await this._reconcileLegacySnapshotIntoGeneration(repository, renewFinal);
          checkpoint.appliedRevision = highWaterRevision;
        } else {
          // Verify high-water parity against legacy counts; reconcile if concurrent phase-2 writes touched copied rows.
          const verifyTx = this.database.transaction(legacyStores, 'readonly');
          const verifyDone = generationTransactionResult(verifyTx);
          const [legacyRecs, legacyVers, legacyRevs] = await Promise.all([
            generationRequestResult(verifyTx.objectStore('knowledge').count()),
            generationRequestResult(verifyTx.objectStore('knowledgeVersions').count()),
            generationRequestResult(verifyTx.objectStore('knowledgeReviews').count()),
          ]);
          await verifyDone;
          const genRecs = await repository.countRecords();
          if (genRecs !== legacyRecs) {
            await this._reconcileLegacySnapshotIntoGeneration(repository, renewFinal);
          } else {
            // Check version/review counts match or reconcile missing history rows cleanly.
            const genHistoryTx = this.database.transaction([
              GENERATION_STORE_NAMES.versions,
              GENERATION_STORE_NAMES.reviews,
            ], 'readonly');
            const genHistoryDone = generationTransactionResult(genHistoryTx);
            const [genVers, genRevs] = await Promise.all([
              generationRequestResult(genHistoryTx.objectStore(GENERATION_STORE_NAMES.versions)
                .index('generationSource').count(IDBKeyRange.bound([generationId, ''], [generationId, '\uffff']))),
              generationRequestResult(genHistoryTx.objectStore(GENERATION_STORE_NAMES.reviews)
                .index('generationStatus').count(IDBKeyRange.bound([generationId, ''], [generationId, '\uffff']))),
            ]);
            await genHistoryDone;
            if (genVers !== legacyVers || genRevs !== legacyRevs) {
              await this._reconcileLegacySnapshotIntoGeneration(repository, renewFinal);
            }
          }
        }
      }

      const sources = ['bundled', 'custom', 'learned', 'pack'];
      const countTx = this.database.transaction(legacyStores, 'readonly');
      const countDone = generationTransactionResult(countTx);
      const [expectedRecordCount, expectedVersionCount, expectedReviewCount, ...sourceCountsList] = await Promise.all([
        generationRequestResult(countTx.objectStore('knowledge').count()),
        generationRequestResult(countTx.objectStore('knowledgeVersions').count()),
        generationRequestResult(countTx.objectStore('knowledgeReviews').count()),
        ...sources.map((src) => generationRequestResult(
          countTx.objectStore('knowledge').index('source').count(src)
        )),
      ]);
      await countDone;

      const ready = await this.markGenerationReady(generationId, {
        expectedRecordCount,
        expectedVersionCount,
        expectedReviewCount,
        sourceCounts: Object.fromEntries(sources.map((src, i) => [src, sourceCountsList[i]])),
        beforeChecksumBatch: renewFinal,
      });

      const cleanupTx = this.database.transaction(this.metadataStore, 'readwrite');
      const cleanupDone = generationTransactionResult(cleanupTx);
      const cleanupStore = cleanupTx.objectStore(this.metadataStore);
      cleanupStore.delete(LEGACY_KNOWLEDGE_DUAL_WRITE_KEY);
      cleanupStore.delete(checkpointKey);
      for (const row of journalRows) {
        if (row.value?.revision <= highWaterRevision) {
          cleanupStore.delete(row.key);
        }
      }
      await cleanupDone;

      let activatedPointer = null;
      let cutoverConfig = null;
      if (activate) {
        // Keep the legacy write barrier until both the active pointer and routing
        // configuration are committed. Otherwise a legacy write could land after
        // journal cleanup but before readers switch to the generation.
        await renewFinal();
        activatedPointer = await this.activateGeneration(generationId);
        if (activateCutover) {
          const updatedAt = new Date().toISOString();
          const cutoverTx = this.database.transaction(this.metadataStore, 'readwrite');
          const cutoverDone = generationTransactionResult(cutoverTx);
          cutoverTx.objectStore(this.metadataStore).put({
            key: GENERATION_CUTOVER_KEY,
            value: {
              mode: 'generation',
              activeGenerationId: generationId,
              dualWriteLegacy: Boolean(dualWriteLegacy),
              reason: 'journaled-dual-write-migration',
              updatedAt,
            },
            updatedAt,
          });
          await cutoverDone;
          cutoverConfig = {
            mode: 'generation',
            activeGenerationId: generationId,
            dualWriteLegacy: Boolean(dualWriteLegacy),
            reason: 'journaled-dual-write-migration',
            updatedAt,
          };
          if (typeof BroadcastChannel !== 'undefined') {
            const channel = new BroadcastChannel('demi-generation');
            channel.postMessage({ type: 'generation-cutover-changed', ...cutoverConfig });
            channel.close();
          }
        }
      }

      return {
        generationId,
        state: activate ? 'active' : ready.state,
        recordCount: ready.recordCount,
        versionCount: ready.versionCount,
        reviewCount: ready.reviewCount,
        checksum: ready.checksum,
        highWaterRevision,
        replayedEntries: sortedEntries.length,
        resumed: Boolean(existingCp),
        pointer: activatedPointer,
        cutover: cutoverConfig,
      };
    } finally {
      await releaseLegacyKnowledgeWriteBarrier(this.database, finalBarrier);
    }
  }

  async _replayJournalEntry(repository, entry) {
    switch (entry.op) {
      case 'putRecord':
        await repository.putRecord(entry.record, { source: entry.source || entry.record?.source || 'learned' });
        break;
      case 'putRecords':
        await repository.putRecords(entry.records || [], {
          source: entry.source || 'pack',
          conflictPolicy: entry.conflictPolicy || 'replace',
        });
        break;
      case 'deleteRecord':
        await repository.deleteRecord(entry.source || 'learned', entry.recordId);
        break;
      case 'replaceSource':
        await repository.replaceSource(entry.source, entry.records || []);
        break;
      case 'replacePack':
        await repository.replacePack(entry.packId, entry.records || []);
        break;
      case 'removePack':
        await repository.removePack(entry.packId);
        break;
      case 'mergeHistory':
        await repository.mergeHistory({ versions: entry.versions || [], reviews: entry.reviews || [] });
        break;
      case 'createReviewProposal':
        await this._reconcileLegacyRecordVersionsReviews(repository, entry.source || 'learned', entry.recordId);
        break;
      case 'resolveReviewProposal':
        await this._reconcileLegacyRecordVersionsReviews(repository, entry.source || 'learned', entry.recordId);
        break;
      default:
        break;
    }
  }

  async _reconcileLegacyRecordVersionsReviews(repository, source, recordId) {
    const tx = this.database.transaction(['knowledge', 'knowledgeVersions', 'knowledgeReviews'], 'readonly');
    const done = generationTransactionResult(tx);
    const [rec, vers, revs] = await Promise.all([
      recordId ? generationRequestResult(tx.objectStore('knowledge').get([source, recordId])) : Promise.resolve(null),
      recordId ? generationRequestResult(tx.objectStore('knowledgeVersions').index('sourceRecord').getAll([source, recordId])) : Promise.resolve([]),
      recordId ? generationRequestResult(tx.objectStore('knowledgeReviews').index('sourceRecord').getAll([source, recordId])) : Promise.resolve([]),
    ]);
    await done;
    if (rec) {
      await repository.putRecords([rec]);
    } else if (recordId) {
      await repository.deleteRecord(source, recordId);
    }
    if (vers.length) {
      const delTx = this.database.transaction([GENERATION_STORE_NAMES.versions, GENERATION_STORE_NAMES.manifests], 'readwrite');
      const delDone = generationTransactionResult(delTx);
      guardGenerationWritable(delTx, repository.generationId);
      const vStore = delTx.objectStore(GENERATION_STORE_NAMES.versions);
      const existing = await generationRequestResult(vStore.index('generationRecord').getAllKeys([repository.generationId, source, recordId]));
      for (const k of existing) vStore.delete(k);
      for (const v of vers) vStore.put({ ...v, generationId: repository.generationId });
      await delDone;
    }
    if (revs.length) {
      const rTx = this.database.transaction([GENERATION_STORE_NAMES.reviews, GENERATION_STORE_NAMES.manifests], 'readwrite');
      const rDone = generationTransactionResult(rTx);
      guardGenerationWritable(rTx, repository.generationId);
      const rStore = rTx.objectStore(GENERATION_STORE_NAMES.reviews);
      for (const r of revs) rStore.put({ ...r, generationId: repository.generationId });
      await rDone;
    }
  }

  async _reconcileLegacySnapshotIntoGeneration(repository, renewBarrier) {
    const generationId = repository.generationId;
    const stores = [
      GENERATION_STORE_NAMES.records,
      ...GENERATION_POSTING_STORES,
      GENERATION_STORE_NAMES.versions,
      GENERATION_STORE_NAMES.reviews,
    ];
    for (const storeName of stores) {
      while (true) {
        await renewBarrier?.();
        const tx = this.database.transaction(storeName, 'readwrite');
        const done = generationTransactionResult(tx);
        const store = tx.objectStore(storeName);
        const keys = await generationRequestResult(store.getAllKeys(generationStoreRange(storeName, generationId), this.batchSize));
        for (const key of keys) store.delete(key);
        await done;
        if (keys.length < this.batchSize) break;
      }
    }
    for (const [legacyStore, target] of [
      ['knowledge', 'records'],
      ['knowledgeVersions', 'versions'],
      ['knowledgeReviews', 'reviews'],
    ]) {
      let afterKey = null;
      while (true) {
        await renewBarrier?.();
        const tx = this.database.transaction(legacyStore, 'readonly');
        const done = generationTransactionResult(tx);
        const store = tx.objectStore(legacyStore);
        const range = afterKey === null ? undefined : IDBKeyRange.lowerBound(afterKey, true);
        const [rows, keys] = await Promise.all([
          generationRequestResult(store.getAll(range, this.batchSize)),
          generationRequestResult(store.getAllKeys(range, this.batchSize)),
        ]);
        await done;
        if (!rows.length) break;
        if (target === 'records') await repository.putRecords(rows);
        else if (target === 'versions') await repository.putVersions(rows);
        else await repository.putReviewProposals(rows);
        afterKey = keys.at(-1);
        if (rows.length < this.batchSize) break;
      }
    }
  }

  async cleanupOldGenerations({ retainCount = 1 } = {}) {
    if (!Number.isInteger(retainCount) || retainCount < 0 || retainCount > 10) {
      throw new RangeError('retainCount must be an integer between 0 and 10.');
    }
    const [pointer, manifests] = await Promise.all([
      this.getPointer(),
      this.listGenerations(),
    ]);
    const activeId = pointer?.generationId || null;

    // Never delete active, in-progress building/validating, or newest retained generations.
    const deleting = manifests.filter((m) => m.state === 'deleting' && m.generationId !== activeId);
    const retained = manifests
      .filter((m) => ['retained', 'ready'].includes(m.state) && m.generationId !== activeId)
      .sort((a, b) =>
        String(b.retainedAt || b.activatedAt || b.createdAt || '').localeCompare(
          String(a.retainedAt || a.activatedAt || a.createdAt || '')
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

  async deleteGeneration(generationId) {
    requireNonEmptyString(generationId, 'generationId');
    const transaction = this.database.transaction(
      [this.metadataStore, GENERATION_STORE_NAMES.manifests],
      'readwrite'
    );
    const completed = generationTransactionResult(transaction);
    const metadata = transaction.objectStore(this.metadataStore);
    const manifests = transaction.objectStore(GENERATION_STORE_NAMES.manifests);
    const [pointer, manifest, dualWrite] = await Promise.all([
      generationRequestResult(metadata.get(GENERATION_ACTIVE_POINTER_KEY)),
      generationRequestResult(manifests.get(generationId)),
      generationRequestResult(metadata.get(LEGACY_KNOWLEDGE_DUAL_WRITE_KEY)),
    ]);
    if (pointer?.generationId === generationId) {
      transaction.abort();
      await completed.catch(() => {});
      throw new Error('Cannot delete the active generation.');
    }
    if (dualWrite?.value?.active && dualWrite.value.generationId === generationId) {
      transaction.abort();
      await completed.catch(() => {});
      throw new Error('Cannot delete a generation while a dual-write migration targets it.');
    }
    if (!manifest) {
      transaction.abort();
      await completed.catch(() => {});
      return false;
    }
    manifests.put({ ...manifest, state: 'deleting', updatedAt: new Date().toISOString() });
    await completed;

    const stores = [
      GENERATION_STORE_NAMES.records,
      GENERATION_STORE_NAMES.tokens,
      GENERATION_STORE_NAMES.aliases,
      GENERATION_STORE_NAMES.vectors,
      GENERATION_STORE_NAMES.pretrainedVectors,
      GENERATION_STORE_NAMES.versions,
      GENERATION_STORE_NAMES.reviews,
    ];
    for (const storeName of stores) {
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
      removeManifest.objectStore(this.metadataStore).delete(`${GENERATION_MIGRATION_PREFIX}${generationId}`);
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
  constructor(database, generationId, {
    metadataStore = 'metadata',
    allowActiveWrites = false,
    expectedPointerRevision = null,
    bypassGenerationWriteBarrier = false,
  } = {}) {
    if (!database || typeof database.transaction !== 'function') {
      throw new TypeError('database must be an open IndexedDB database.');
    }
    this.database = database;
    this.generationId = requireNonEmptyString(generationId, 'generationId');
    this.metadataStore = requireNonEmptyString(metadataStore, 'metadataStore');
    this.allowActiveWrites = Boolean(allowActiveWrites);
    this.expectedPointerRevision = expectedPointerRevision ?? null;
    this.bypassGenerationWriteBarrier = Boolean(bypassGenerationWriteBarrier);
  }

  _hasMetadataStore() {
    return Boolean(this.database.objectStoreNames?.contains?.(this.metadataStore));
  }

  _writeStores(baseStores) {
    const stores = [...baseStores, GENERATION_STORE_NAMES.manifests];
    if (this._hasMetadataStore()) stores.push(this.metadataStore);
    return [...new Set(stores)];
  }

  _readStores(baseStores) {
    const stores = [...baseStores];
    if (this.expectedPointerRevision != null && this._hasMetadataStore()) {
      stores.push(this.metadataStore);
    }
    return [...new Set(stores)];
  }

  _guardWrite(transaction) {
    guardGenerationWritable(transaction, this.generationId, {
      allowActiveWrites: this.allowActiveWrites,
      expectedPointerRevision: this.expectedPointerRevision,
      metadataStore: this.metadataStore,
      bypassGenerationWriteBarrier: this.bypassGenerationWriteBarrier,
    });
  }

  _guardRead(transaction) {
    guardGenerationReadSnapshot(transaction, {
      metadataStore: this.metadataStore,
      generationId: this.generationId,
      expectedPointerRevision: this.expectedPointerRevision,
    });
  }

  normalizeKnowledgeRecord(record, source = 'pack') {
    return normalizeGenerationRecord(record, source);
  }

  async getKnowledgeMetadata(key) {
    requireNonEmptyString(key, 'metadata key');
    if (!this._hasMetadataStore()) return undefined;
    const transaction = this.database.transaction(this.metadataStore, 'readonly');
    const completed = generationTransactionResult(transaction);
    const value = await generationRequestResult(
      transaction.objectStore(this.metadataStore).get(key)
    );
    await completed;
    return value?.value;
  }

  async setKnowledgeMetadata(key, value) {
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

  async _getPretrainedMetadata() {
    return this.getKnowledgeMetadata('pretrained-embedding-v1').catch(() => null);
  }

  async _addCachedPretrainedEmbeddings(records, knownMetadata = null) {
    try {
      const metadata = knownMetadata || await this._getPretrainedMetadata();
      if (!metadata?.ready || !records.length) return;
      const embedding = await import('../../engines/retrieval/pretrainedEmbedding.js');
      const vectors = await embedding.embedTextsPretrained(records.map(getGenerationEmbeddingInput));
      if (!vectors) return;
      for (let i = 0; i < records.length; i += 1) {
        const vector = vectors[i];
        records[i].pretrainedEmbedding = embedding.quantizePretrainedEmbedding(vector);
        records[i].pretrainedVectorKeys = embedding.pretrainedEmbeddingKeys(vector);
        records[i].pretrainedEmbeddingVersion = embedding.PRETRAINED_EMBEDDING_VERSION;
      }
    } catch {
      // Fall back cleanly to deterministic lexical/subword indexes if model cache unavailable.
    }
  }

  async _addCachedPretrainedEmbeddingsInBatches(records, batchSize = 16) {
    const metadata = await this._getPretrainedMetadata();
    if (!metadata?.ready || !records.length) return;
    for (let offset = 0; offset < records.length; offset += batchSize) {
      await this._addCachedPretrainedEmbeddings(records.slice(offset, offset + batchSize), metadata);
    }
  }

  async putRecords(records, {
    source: fallbackSource = 'pack',
    batchSize = 250,
    conflictPolicy = 'replace',
    onProgress,
  } = {}) {
    if (!Array.isArray(records)) {
      throw new TypeError('records must be an array.');
    }
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 2000) {
      throw new RangeError('batchSize must be between 1 and 2000.');
    }
    if (!['replace', 'skip'].includes(conflictPolicy)) {
      throw new Error('conflictPolicy must be "replace" or "skip".');
    }
    if (onProgress !== undefined && typeof onProgress !== 'function') {
      throw new TypeError('onProgress must be a function.');
    }

    const seen = new Set();
    const prepared = records.map((record) => {
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new TypeError('Every generation record must be an object.');
      }
      const source = requireNonEmptyString(record.source || fallbackSource || 'pack', 'record.source');
      const normalized = normalizeGenerationRecord(record, source, record.id);
      const recordId = normalized.id;
      const identity = JSON.stringify([source, recordId]);
      if (seen.has(identity)) {
        throw new Error(`Duplicate record identity in generation batch: ${source}/${recordId}.`);
      }
      seen.add(identity);
      const canonical = { ...normalized, generationId: this.generationId };
      return canonical;
    });

    if (prepared.length === 0) return { written: 0, skipped: 0, batches: 0 };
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
      const transaction = this.database.transaction(storeNames, 'readwrite');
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

        if (conflictPolicy === 'replace') {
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
   * @param {Record<string, any>} record
   * @param {{ source?: string }} [options]
   * @returns {Promise<Record<string, any>>}
   */
  async putRecord(record, { source = record?.source || 'learned' } = {}) {
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new TypeError('record must be an object.');
    }
    if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    const normalized = normalizeGenerationRecord(record, source, record.id);
    const recordId = normalized.id;
    const canonical = { ...normalized, generationId: this.generationId, source };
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
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const versionsStore = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    const currentRequest = recordsStore.get([this.generationId, source, recordId]);
    currentRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read current generation record.');
    currentRequest.onsuccess = () => {
      const current = currentRequest.result || null;
      const versionsRequest = versionsStore.index('generationRecord')
        .getAll([this.generationId, source, recordId]);
      versionsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read generation versions.');
      versionsRequest.onsuccess = () => {
        queueGenerationVersionChange(
          versionsStore,
          versionsRequest.result,
          current,
          canonical,
          source,
          this.generationId,
        );
        recordsStore.put(canonical);
      };
    };

    for (const storeName of GENERATION_POSTING_STORES) {
      const postingStore = transaction.objectStore(storeName);
      const oldRows = postingStore.index('record').getAll(IDBKeyRange.only(recordKey));
      oldRows.onerror = () => abortGenerationTransaction(transaction, 'Failed to clean old generation postings.');
      oldRows.onsuccess = () => {
        for (const row of oldRows.result) postingStore.delete(row.key);
        const rows = buildGenerationIndexRows(canonical, {
          generationId: this.generationId,
        })[storeName];
        for (const row of rows) postingStore.put(row);
      };
    }

    await completed;
    return canonical;
  }

  /** @param {{ source?: string, afterId?: string | null, limit?: number, approvedOnly?: boolean, query?: string }} [options] */
  async getPage({
    source = 'learned',
    afterId = null,
    limit = 50,
    approvedOnly = true,
    query = '',
  } = {}) {
    if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    if (afterId !== null) requireNonEmptyString(afterId, 'afterId');
    if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
      throw new RangeError('limit must be between 1 and 200.');
    }

    const normalizedQuery = normalizeText(query);
    if (normalizedQuery) {
      const queryTokens = uniqueStrings(normalizedQuery.split(' ').filter(Boolean), 12);
      if (!queryTokens.length) {
        return { records: [], nextCursor: null, hasMore: false, limit, generationId: this.generationId };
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
      const rarest = counts.filter((item) => item.count > 0)
        .sort((left, right) => left.count - right.count || left.token.localeCompare(right.token))[0];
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

      const records = [];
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
        const candidates = await Promise.all(postings.map((posting) =>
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
          const searchable = [
            record.question,
            record.answer,
            ...(record.keywords || []),
            ...(record.aliases || []),
          ].join(' ');
          if (normalizeText(searchable).includes(normalizedQuery) ||
            normalizeSearchText(searchable).includes(normalizeSearchText(query))) {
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
    const records = [];
    let hasMore = false;
    const cursorTask = new Promise((resolve, reject) => {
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
        if (!approvedOnly || record.status === 'approved') {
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
  async countRecords(source = null) {
    if (source !== null && !['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.records, 'readonly');
    const completed = generationTransactionResult(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const countIndex = store.index('generationSource');
    const count = source === null
      ? await Promise.all(['bundled', 'custom', 'learned', 'pack'].map((entrySource) =>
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
  } = {}) {
    if (!Number.isInteger(offset) || offset < 0) {
      throw new RangeError('offset must be a non-negative integer.');
    }
    if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
      throw new RangeError('limit must be between 1 and 200.');
    }

    let afterId = null;
    let matched = 0;
    const records = [];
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
  async getRecordsByIds(ids, { source = 'learned' } = {}) {
    if (!Array.isArray(ids)) throw new TypeError('ids must be an array.');
    requireNonEmptyString(source, 'source');
    const uniqueIds = [...new Set(ids.map((id) => requireNonEmptyString(id, 'recordId')))];
    if (!uniqueIds.length) return [];

    const transaction = this.database.transaction(GENERATION_STORE_NAMES.records, 'readonly');
    const completed = generationTransactionResult(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const requests = uniqueIds.map((id) => generationRequestResult(
      store.get([this.generationId, source, id])
    ));
    const records = await Promise.all(requests);
    await completed;
    return records.filter(Boolean);
  }

  async getRecord(source, recordId) {
    requireNonEmptyString(source, 'source');
    if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    requireNonEmptyString(recordId, 'recordId');
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.records, 'readonly');
    const completed = generationTransactionResult(transaction);
    const request = transaction.objectStore(GENERATION_STORE_NAMES.records)
      .get([this.generationId, source, recordId]);
    const record = await generationRequestResult(request);
    await completed;
    return record ?? null;
  }

  async _replaceRecordsByIndex(indexName, indexKey, records, source) {
    if (!Array.isArray(records)) throw new TypeError('records must be an array.');
    const seen = new Set();
    const canonicalList = records.map((record) => {
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new TypeError('Every replacement record must be an object.');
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
    const transaction = this.database.transaction(storeNames, 'readwrite');
    const completed = generationTransactionResult(transaction);
    this._guardWrite(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const currentRequest = recordsStore.index(indexName).getAll(IDBKeyRange.only(indexKey));
    currentRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to load records for replacement.');
    currentRequest.onsuccess = () => {
      const currentRecords = currentRequest.result;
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
        if (current) recordsStore.delete([this.generationId, source, id]);
      }
    };

    await completed;
    return { written: prepared.length };
  }

  async replaceSource(source, records) {
    if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    const result = await this._replaceRecordsByIndex(
      'generationSource',
      [this.generationId, source],
      records,
      source,
    );
    return result;
  }

  async replacePack(packId, records) {
    if (typeof packId !== 'string' || !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(packId)) {
      throw new Error('Invalid knowledge pack ID.');
    }
    if (!Array.isArray(records)) throw new TypeError('records must be an array.');
    const prepared = records.map((record) => ({ ...record, packId }));
    const result = await this._replaceRecordsByIndex(
      'generationPackSource',
      [this.generationId, packId, 'pack'],
      prepared,
      'pack',
    );
    return { packId, written: result.written };
  }

  async removePack(packId) {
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

  async deleteRecord(source, recordId) {
    requireNonEmptyString(source, 'source');
    if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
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
    this._guardWrite(transaction);
    transaction.objectStore(GENERATION_STORE_NAMES.records)
      .delete([this.generationId, source, recordId]);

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
      oldRows.onsuccess = () => {
        for (const row of oldRows.result) postingStore.delete(row.key);
      };
    }

    await completed;
    return true;
  }

  async _searchByPosting(storeName, value, {
    source,
    approvedOnly = false,
    limit = 200,
  } = {}) {
    if (!GENERATION_POSTING_STORES.includes(storeName)) {
      throw new TypeError('Unknown generation posting store.');
    }
    requireNonEmptyString(value, 'lookup value');
    if (source !== undefined) requireNonEmptyString(source, 'source');
    if (!Number.isInteger(limit) || limit < 1 || limit > 5000) {
      throw new RangeError('limit must be between 1 and 5000.');
    }

    const transaction = this.database.transaction([
      GENERATION_STORE_NAMES.records,
      storeName,
    ], 'readonly');
    const completed = generationTransactionResult(transaction);
    const recordsStore = transaction.objectStore(GENERATION_STORE_NAMES.records);
    const postingIndex = transaction.objectStore(storeName)
      .index(source === undefined ? 'generationValue' : 'generationValueSource');
    const postingKey = source === undefined
      ? [this.generationId, value]
      : [this.generationId, value, source];
    const records = await new Promise((resolve, reject) => {
      const cursorRequest = postingIndex.openCursor(IDBKeyRange.only(postingKey));
      const matches = [];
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
   * @returns {Promise<Array<Record<string, any>>>}
   */
  async searchHybridCandidates(query, {
    source = null,
    maxCandidates = 1200,
    limitPerTerm = 120,
    maxIndexedTerms = 6,
    minScore = 0.05,
    pretrainedQueryVector = null,
  } = {}) {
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

    const merged = new Map();
    for (const item of vectorResults) {
      const record = item.record;
      merged.set(JSON.stringify([record.source, record.id]), record);
    }
    for (const record of lexical) {
      const key = JSON.stringify([record.source, record.id]);
      if (!merged.has(key)) merged.set(key, record);
    }
    return [...merged.values()].slice(0, maxCandidates);
  }

  /**
   * @param {Float32Array} queryVector
   * @param {{ source?: string | null, limit?: number, candidateLimit?: number, minScore?: number }} [options]
   * @returns {Promise<Array<{ record: Record<string, any>, score: number }>>}
   */
  async searchPretrainedVectors(queryVector, {
    source = null,
    limit = 20,
    candidateLimit = 500,
    minScore = 0.05,
  } = {}) {
    if (!(queryVector instanceof Float32Array) ||
      queryVector.length !== PRETRAINED_EMBEDDING_DIMENSIONS) {
      throw new TypeError('Invalid pretrained query vector.');
    }
    if (source !== null && !['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
      !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
      typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
      throw new RangeError('Invalid generation pretrained vector search parameters.');
    }

    const vectorKeys = pretrainedEmbeddingKeys(queryVector);
    if (!vectorKeys.length) return [];
    const transaction = this.database.transaction(
      GENERATION_STORE_NAMES.pretrainedVectors,
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    const index = transaction.objectStore(GENERATION_STORE_NAMES.pretrainedVectors)
      .index(source === null ? 'generationValue' : 'generationValueSource');
    const counts = await Promise.all(vectorKeys.map(async (key) => ({
      key,
      count: await generationRequestResult(index.count(
        source === null
          ? [this.generationId, key]
          : [this.generationId, key, source]
      )),
    })));
    await completed;

    const rarestKeys = counts
      .filter((item) => item.count > 0)
      .sort((left, right) => left.count - right.count || left.key.localeCompare(right.key))
      .slice(0, 6);
    if (!rarestKeys.length) return [];
    const groups = await Promise.all(rarestKeys.map(({ key }) =>
      this.searchByPretrainedVectorKey(key, {
        source: source || undefined,
        limit: candidateLimit,
      })
    ));
    const unique = new Map();
    for (const record of groups.flat()) {
      if (!record || record.status !== 'approved' ||
        !(record.pretrainedEmbedding instanceof Int8Array) ||
        (source && record.source !== source)) continue;
      unique.set(JSON.stringify([record.source, record.id]), record);
    }
    return [...unique.values()]
      .map((record) => ({
        record,
        score: cosineQuantizedEmbedding(record.pretrainedEmbedding, queryVector),
      }))
      .filter((item) => item.score >= minScore)
      .sort((left, right) => right.score - left.score ||
        left.record.source.localeCompare(right.record.source) ||
        left.record.id.localeCompare(right.record.id))
      .slice(0, limit);
  }

  /**
   * @param {string} query
   * @param {{ source?: string | null, limit?: number, candidateLimit?: number, minScore?: number }} [options]
   * @returns {Promise<Array<{ record: Record<string, any>, score: number }>>}
   */
  async searchVectors(query, {
    source = null,
    limit = 20,
    candidateLimit = 500,
    minScore = 0.05,
  } = {}) {
    if (typeof query !== 'string' || !query.trim()) return [];
    if (source !== null && !['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
      !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
      typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
      throw new RangeError('Invalid generation vector search parameters.');
    }

    const queryVector = embedTextOffline(query);
    const vectorKeys = getOfflineVectorKeys(query, 12);
    if (!vectorKeys.length) return [];

    const transaction = this.database.transaction(GENERATION_STORE_NAMES.vectors, 'readonly');
    const completed = generationTransactionResult(transaction);
    const index = transaction.objectStore(GENERATION_STORE_NAMES.vectors)
      .index(source === null ? 'generationValue' : 'generationValueSource');
    const counts = await Promise.all(vectorKeys.map(async (key) => ({
      key,
      count: await generationRequestResult(index.count(
        source === null
          ? [this.generationId, key]
          : [this.generationId, key, source]
      )),
    })));
    await completed;

    const rarestKeys = counts
      .filter((item) => item.count > 0)
      .sort((left, right) => left.count - right.count || left.key.localeCompare(right.key))
      .slice(0, 6);
    if (!rarestKeys.length) return [];

    const groups = await Promise.all(rarestKeys.map(({ key }) =>
      this.searchByVectorKey(key, {
        source: source || undefined,
        limit: candidateLimit,
      })
    ));
    const unique = new Map();
    for (const record of groups.flat()) {
      if (!record || record.status !== 'approved' || (source && record.source !== source)) continue;
      unique.set(JSON.stringify([record.source, record.id]), record);
    }

    return [...unique.values()]
      .map((record) => {
        const text = [
          record.question,
          record.answer,
          ...(record.aliases || []),
          ...(record.keywords || []),
        ].join(' ');
        return { record, score: cosineSimilarity(queryVector, embedTextOffline(text)) };
      })
      .filter((item) => item.score >= minScore)
      .sort((left, right) => right.score - left.score ||
        left.record.source.localeCompare(right.record.source) ||
        left.record.id.localeCompare(right.record.id))
      .slice(0, limit);
  }

  /**
   * @param {string} query
   * @param {{ limitPerTerm?: number, maxCandidates?: number, maxIndexedTerms?: number, source?: string | null }} [options]
   * @returns {Promise<Array<Record<string, any>>>}
   */
  async searchCandidates(query, options = {}) {
    const {
      limitPerTerm = 120,
      maxCandidates = 1200,
      maxIndexedTerms = 6,
      source = null,
    } = options;
    const normalizedQuery = normalizeText(query);
    if (!normalizedQuery) return [];
    if (source !== null && !['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
    if (!Number.isInteger(limitPerTerm) || limitPerTerm < 1 || limitPerTerm > 5000 ||
      !Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 10000 ||
      !Number.isInteger(maxIndexedTerms) || maxIndexedTerms < 1 || maxIndexedTerms > 12) {
      throw new RangeError('Invalid generation search limits.');
    }

    const queryTokens = uniqueStrings(normalizedQuery.split(' ').filter(Boolean), 12);
    const transaction = this.database.transaction([
      GENERATION_STORE_NAMES.records,
      GENERATION_STORE_NAMES.tokens,
    ], 'readonly');
    const completed = generationTransactionResult(transaction);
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

    const rarestTokens = tokenCounts
      .filter(({ count }) => count > 0)
      .sort((left, right) => left.count - right.count || left.token.localeCompare(right.token))
      .slice(0, maxIndexedTerms);
    const [aliasRecords, tokenGroups] = await Promise.all([
      source === null
        ? this.searchByAlias(normalizedQuery, { limit: limitPerTerm })
        : Promise.resolve([]),
      Promise.all(rarestTokens.map(({ token }) => this.searchByToken(token, {
        source: source || undefined,
        limit: limitPerTerm,
      }))),
    ]);

    const priority = { learned: 3, custom: 2, bundled: 1, pack: 0 };
    const byIdentity = new Map();
    for (const record of [...exactGroups, aliasRecords, ...tokenGroups].flat()) {
      if (!record || record.status !== 'approved' || (source && record.source !== source)) continue;
      const identity = `${record.id}::${record.normalizedQuestion}`;
      const existing = byIdentity.get(identity);
      if (!existing || priority[record.source] > priority[existing.source]) {
        byIdentity.set(identity, record);
      }
    }

    return [...byIdentity.values()]
      .map((record) => {
        const recordTokens = new Set(record.tokens || []);
        const matchedTokenCount = queryTokens.reduce(
          (count, token) => count + Number(recordTokens.has(token)),
          0
        );
        return {
          record,
          exactQuestion: Number(record.normalizedQuestion === normalizedQuery),
          exactAlias: Number(record.normalizedAliases?.includes(normalizedQuery)),
          matchedTokenCount,
          tokenCoverage: matchedTokenCount / Math.max(1, queryTokens.length),
        };
      })
      .sort((left, right) =>
        right.exactQuestion - left.exactQuestion ||
        right.exactAlias - left.exactAlias ||
        right.tokenCoverage - left.tokenCoverage ||
        right.matchedTokenCount - left.matchedTokenCount ||
        priority[right.record.source] - priority[left.record.source] ||
        left.record.id.localeCompare(right.record.id)
      )
      .slice(0, maxCandidates)
      .map(({ record }) => record);
  }

  /** @param {string} token */
  async searchByToken(token, options = {}) {
    return this._searchByPosting(GENERATION_STORE_NAMES.tokens, token, options);
  }

  /** @param {string} alias */
  async searchByAlias(alias, options = {}) {
    return this._searchByPosting(GENERATION_STORE_NAMES.aliases, alias, options);
  }

  /** @param {string} vectorKey */
  async searchByVectorKey(vectorKey, options = {}) {
    return this._searchByPosting(GENERATION_STORE_NAMES.vectors, vectorKey, options);
  }

  /** @param {string} vectorKey */
  async searchByPretrainedVectorKey(vectorKey, options = {}) {
    return this._searchByPosting(GENERATION_STORE_NAMES.pretrainedVectors, vectorKey, options);
  }

  async putVersions(versions, { ignoreConflicts = false } = {}) {
    if (!Array.isArray(versions)) throw new TypeError('versions must be an array.');
    const prepared = versions.map((version) => {
      if (!version || typeof version !== 'object' || Array.isArray(version)) {
        throw new TypeError('Every generation version must be an object.');
      }
      const source = requireNonEmptyString(version.source, 'version.source');
      const recordId = requireNonEmptyString(version.recordId, 'version.recordId');
      const versionId = requireNonEmptyString(version.versionId, 'version.versionId');
      return {
        ...version,
        generationId: this.generationId,
        source,
        recordId,
        versionId,
      };
    });
    const seen = new Set();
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
      request.onsuccess = () => {
        if (request.result) {
          if (!ignoreConflicts && JSON.stringify(request.result) !== JSON.stringify(version)) {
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

  async getVersions(source, recordId) {
    requireNonEmptyString(source, 'source');
    requireNonEmptyString(recordId, 'recordId');
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.versions, 'readonly');
    const completed = generationTransactionResult(transaction);
    const request = transaction.objectStore(GENERATION_STORE_NAMES.versions)
      .index('generationRecord')
      .getAll([this.generationId, source, recordId]);
    const versions = await generationRequestResult(request);
    await completed;
    return versions.sort((left, right) =>
      String(left.recordedAt || left.createdAt || '').localeCompare(
        String(right.recordedAt || right.createdAt || '')
      )
    );
  }

  /** @param {{ afterKey?: string[] | null, limit?: number }} [options] */
  async getVersionPage({ afterKey = null, limit = 200 } = {}) {
    if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
      (afterKey !== null && (!Array.isArray(afterKey) || afterKey.length !== 3 ||
        afterKey.some((part) => typeof part !== 'string' || !part)))) {
      throw new RangeError('Invalid generation version page cursor or limit.');
    }
    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.versions]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.versions);
    const lower = afterKey === null
      ? IDBKeyRange.lowerBound([this.generationId, '', '', ''])
      : IDBKeyRange.lowerBound([this.generationId, ...afterKey], true);
    const request = store.openCursor(lower);
    const records = [];
    let nextCursor = null;
    let hasMore = false;
    const cursorTask = new Promise((resolve, reject) => {
      request.onerror = () => reject(
        request.error || new Error('Unable to read a generation version page.')
      );
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) {
          resolve();
          return;
        }
        const version = cursor.value;
        if (version.generationId !== this.generationId) {
          resolve();
          return;
        }
        if (records.length === limit) {
          hasMore = true;
          resolve();
          return;
        }
        records.push(version);
        nextCursor = [version.source, version.recordId, version.versionId];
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

  /** @param {{ afterId?: string | null, limit?: number }} [options] */
  async getReviewPage({ afterId = null, limit = 200 } = {}) {
    if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
      (afterId !== null && (typeof afterId !== 'string' || !afterId))) {
      throw new RangeError('Invalid generation review page cursor or limit.');
    }
    const transaction = this.database.transaction(
      this._readStores([GENERATION_STORE_NAMES.reviews]),
      'readonly',
    );
    const completed = generationTransactionResult(transaction);
    this._guardRead(transaction);
    const store = transaction.objectStore(GENERATION_STORE_NAMES.reviews);
    const lower = afterId === null
      ? IDBKeyRange.lowerBound([this.generationId, ''])
      : IDBKeyRange.lowerBound([this.generationId, afterId], true);
    const request = store.openCursor(lower);
    const records = [];
    let nextCursor = null;
    let hasMore = false;
    const cursorTask = new Promise((resolve, reject) => {
      request.onerror = () => reject(
        request.error || new Error('Unable to read a generation review page.')
      );
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) {
          resolve();
          return;
        }
        const proposal = cursor.value;
        if (proposal.generationId !== this.generationId) {
          resolve();
          return;
        }
        if (records.length === limit) {
          hasMore = true;
          resolve();
          return;
        }
        records.push(proposal);
        nextCursor = proposal.proposalId;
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

  /** @param {{ versions?: Array<Record<string, any>>, reviews?: Array<Record<string, any>> }} [history] */
  async mergeHistory({ versions = [], reviews = [] } = {}) {
    const validVersions = Array.isArray(versions) && versions.every((version) =>
      version && typeof version.source === 'string' &&
      typeof version.recordId === 'string' && typeof version.versionId === 'string'
    );
    const validReviews = Array.isArray(reviews) && reviews.every((proposal) =>
      proposal && typeof proposal.proposalId === 'string'
    );
    if (!validVersions || !validReviews) {
      throw new TypeError('Generation history is invalid.');
    }
    const preparedVersions = versions.map((version) => ({
      ...version,
      generationId: this.generationId,
    }));
    const preparedReviews = reviews.map((proposal) => ({
      ...proposal,
      generationId: this.generationId,
    }));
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
        else if (JSON.stringify(existing) !== JSON.stringify(version)) {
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

  async putReviewProposals(proposals, { ignoreConflicts = false } = {}) {
    if (!Array.isArray(proposals)) throw new TypeError('proposals must be an array.');
    const prepared = proposals.map((proposal) => {
      if (!proposal || typeof proposal !== 'object' || Array.isArray(proposal)) {
        throw new TypeError('Every generation review proposal must be an object.');
      }
      return {
        ...proposal,
        generationId: this.generationId,
        proposalId: requireNonEmptyString(proposal.proposalId, 'proposal.proposalId'),
        status: requireNonEmptyString(proposal.status, 'proposal.status'),
      };
    });
    const seen = new Set();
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
      request.onsuccess = () => {
        if (request.result) {
          if (!ignoreConflicts && JSON.stringify(request.result) !== JSON.stringify(proposal)) {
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

  async getReviewProposals({ status } = {}) {
    if (status !== undefined) requireNonEmptyString(status, 'status');
    const transaction = this.database.transaction(GENERATION_STORE_NAMES.reviews, 'readonly');
    const completed = generationTransactionResult(transaction);
    const index = transaction.objectStore(GENERATION_STORE_NAMES.reviews)
      .index(status === undefined ? 'generationStatus' : 'generationStatus');
    const key = status === undefined
      ? IDBKeyRange.bound([this.generationId, ''], [this.generationId, '\uffff'])
      : IDBKeyRange.only([this.generationId, status]);
    const proposals = await generationRequestResult(index.getAll(key));
    await completed;
    return proposals.sort((left, right) =>
      String(left.createdAt || '').localeCompare(String(right.createdAt || ''))
    );
  }


  /**
   * @param {{ recordId: string, source?: string, proposedRecord: Record<string, any>, similarity?: number }} options
   * @returns {Promise<Record<string, any>>}
   */
  async createReviewProposal({
    recordId,
    source = 'learned',
    proposedRecord,
    similarity,
  } = {}) {
    requireNonEmptyString(recordId, 'recordId');
    if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
      throw new Error(`Invalid knowledge source: ${source}.`);
    }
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
    let createdProposal;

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
        let base = versionsRequest.result.find((version) =>
          JSON.stringify(generationRecordSnapshot(version.content)) === currentSignature
        );
        if (!base) {
          const now = new Date().toISOString();
          base = {
            generationId: this.generationId,
            source,
            recordId,
            versionId: generationVersionId(),
            content: generationRecordSnapshot(current),
            createdAt: typeof current.createdAt === 'string'
              ? current.createdAt
              : (typeof current.updatedAt === 'string' ? current.updatedAt : now),
            recordedAt: generationNextVersionTimestamp(versionsRequest.result, now),
            status: 'active',
          };
          versionsStore.put(base);
        }

        const proposalId = `review-${globalThis.crypto?.randomUUID?.() ||
          `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`}`;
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
    return createdProposal;
  }

  /**
   * Accepts a review proposal as one atomic generation mutation.
   * Canonical data, every derived posting, pretrained embedding (when ready),
   * version history, and review status commit together. A proposal based on
   * a changed/missing record is marked stale without changing the record or postings.
   */
  async acceptReviewProposal(proposalId, {
    reviewedAt = new Date().toISOString(),
  } = {}) {
    requireNonEmptyString(proposalId, 'proposalId');
    requireNonEmptyString(reviewedAt, 'reviewedAt');
    if (!Number.isFinite(Date.parse(reviewedAt))) {
      throw new TypeError('reviewedAt must be a valid date string.');
    }

    // Precompute optional pretrained embedding outside the IDB write transaction.
    let precomputedAccepted = null;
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
    let resolution;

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

        const acceptedRecord = precomputedAccepted || {
          ...normalizeGenerationRecord({
            ...proposed,
            id: recordId,
            status: 'approved',
            updatedAt: reviewedAt,
          }, source, recordId),
          generationId: this.generationId,
        };
        const versionsRequest = versionsStore.index('generationRecord')
          .getAll([this.generationId, source, recordId]);
        versionsRequest.onerror = () => abortGenerationTransaction(transaction, 'Failed to read versions during proposal acceptance.');
        versionsRequest.onsuccess = () => {
          const versions = versionsRequest.result;
          const currentSnapshot = generationRecordSnapshot(current);
          const nextSnapshot = generationRecordSnapshot(acceptedRecord);
          const currentSignature = JSON.stringify(currentSnapshot);
          const nextSignature = JSON.stringify(nextSnapshot);
          let baseVersion = versions.find((version) =>
            version.versionId === proposal.basedOnVersionId &&
            JSON.stringify(generationRecordSnapshot(version.content)) === currentSignature
          ) || versions.find((version) =>
            JSON.stringify(generationRecordSnapshot(version.content)) === currentSignature
          );

          if (!baseVersion) {
            baseVersion = {
              generationId: this.generationId,
              source,
              recordId,
              versionId: generationVersionId(),
              content: currentSnapshot,
              createdAt: typeof current.createdAt === 'string' ? current.createdAt : reviewedAt,
              recordedAt: generationNextVersionTimestamp(versions, reviewedAt),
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
              versionId: generationVersionId(),
              content: nextSnapshot,
              createdAt: typeof acceptedRecord.createdAt === 'string'
                ? acceptedRecord.createdAt
                : reviewedAt,
              recordedAt: generationNextVersionTimestamp(versions, reviewedAt),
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
    return resolution;
  }

  async rebuildPretrainedEmbeddingIndex({ batchSize = 32, onProgress } = {}) {
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 128) {
      throw new RangeError('batchSize must be between 1 and 128.');
    }
    const embedding = await import('../../engines/retrieval/pretrainedEmbedding.js');
    const total = await this.countRecords();
    let processed = 0;
    let skipped = 0;

    for (const source of ['bundled', 'custom', 'learned', 'pack']) {
      let afterId = null;
      while (true) {
        const page = await this.getPage({
          source,
          afterId,
          limit: Math.min(batchSize, 200),
          approvedOnly: false,
        });
        if (!page.records.length) break;
        const vectors = await embedding.embedTextsPretrained(page.records.map(getGenerationEmbeddingInput));
        if (!vectors) {
          throw new Error('Pretrained embedding model is not available in the browser cache.');
        }

        const writeTx = this.database.transaction(
          this._writeStores([
            GENERATION_STORE_NAMES.records,
            GENERATION_STORE_NAMES.pretrainedVectors,
          ]),
          'readwrite',
        );
        const writeDone = generationTransactionResult(writeTx);
        this._guardWrite(writeTx);
        const recordsStore = writeTx.objectStore(GENERATION_STORE_NAMES.records);
        const postingStore = writeTx.objectStore(GENERATION_STORE_NAMES.pretrainedVectors);

        for (let index = 0; index < page.records.length; index += 1) {
          const snapshot = page.records[index];
          const embeddingFields = {
            pretrainedEmbedding: embedding.quantizePretrainedEmbedding(vectors[index]),
            pretrainedVectorKeys: embedding.pretrainedEmbeddingKeys(vectors[index]),
            pretrainedEmbeddingVersion: embedding.PRETRAINED_EMBEDDING_VERSION,
          };
          const currentRequest = recordsStore.get([this.generationId, snapshot.source, snapshot.id]);
          currentRequest.onerror = () => abortGenerationTransaction(writeTx, 'Failed to re-read record during embedding rebuild.');
          currentRequest.onsuccess = () => {
            const updated = mergeGenerationPretrainedEmbedding(
              currentRequest.result,
              snapshot,
              embeddingFields,
            );
            if (!updated) {
              skipped += 1;
              return;
            }
            recordsStore.put(updated);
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
        afterId = page.nextCursor;
        if (typeof onProgress === 'function') onProgress({ processed, total, skipped });
        if (!page.hasMore || !afterId) break;
      }
    }
    return { processed, total, skipped };
  }

  async clearPretrainedEmbeddingIndex({ batchSize = 250, onProgress } = {}) {
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
      throw new RangeError('batchSize must be between 1 and 1000.');
    }
    const total = await this.countRecords();
    if (this._hasMetadataStore()) {
      await this.setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });
    }
    let processed = 0;

    for (const source of ['bundled', 'custom', 'learned', 'pack']) {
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

  async putKnowledgeRecords(records, options = {}) {
    const source = options.source || 'pack';
    return this.putRecords(records, { ...options, source });
  }

  async putKnowledgeRecord(record, { source = 'learned' } = {}) {
    return this.putRecord(record, { source });
  }

  async getKnowledgeRecordsByIds(ids, { source = 'learned' } = {}) {
    return this.getRecordsByIds(ids, { source });
  }

  async deleteKnowledgeRecord(id, { source = 'learned' } = {}) {
    return this.deleteRecord(source, id);
  }

  async replaceKnowledgeSource(source, records) {
    return this.replaceSource(source, records);
  }

  async replaceKnowledgePack(packId, records) {
    return this.replacePack(packId, records);
  }

  async removeKnowledgePack(packId) {
    return this.removePack(packId);
  }

  async getKnowledgeVersions(recordId, { source = 'learned' } = {}) {
    return this.getVersions(source, recordId);
  }

  async getKnowledgeVersionPage(options = {}) {
    return this.getVersionPage(options);
  }

  async getKnowledgeReviewPage(options = {}) {
    return this.getReviewPage(options);
  }

  async getKnowledgeReviewProposals({ status = 'pending_review' } = {}) {
    return this.getReviewProposals({ status });
  }

  async mergeKnowledgeHistory(history = {}) {
    return this.mergeHistory(history);
  }

  async createKnowledgeReviewProposal(options = {}) {
    return this.createReviewProposal(options);
  }

  async resolveKnowledgeReviewProposal(proposalId, decision) {
    if (decision === 'accept') return this.acceptReviewProposal(proposalId);
    if (decision === 'reject') {
      await this.updateReviewStatus(proposalId, 'rejected');
      return { status: 'rejected' };
    }
    throw new TypeError('Review decision must be accept or reject.');
  }

  async searchKnowledgeCandidates(query, options = {}) {
    return this.searchCandidates(query, options);
  }

  async searchKnowledgeHybridCandidates(query, options = {}) {
    return this.searchHybridCandidates(query, options);
  }

  async searchKnowledgeVectors(query, options = {}) {
    const pretrained = await this.searchPretrainedKnowledgeVectors(query, options);
    if (pretrained?.length) return pretrained;
    return this.searchVectors(query, options);
  }

  async searchPretrainedKnowledgeVectors(query, options = {}) {
    try {
      const metadata = await this.getKnowledgeMetadata('pretrained-embedding-v1').catch(() => null);
      if (!metadata?.ready) return null;
      const embedding = await import('../../engines/retrieval/pretrainedEmbedding.js');
      const [queryVector] = await embedding.embedTextsPretrained([query]);
      if (!queryVector) return null;
      return await this.searchPretrainedVectors(queryVector, options);
    } catch {
      return null;
    }
  }

  async getKnowledgePage(options = {}) {
    return this.getPage(options);
  }

  async listKnowledgeRecords(options = {}) {
    return this.listRecords(options);
  }

  /** @param {'bundled' | 'custom' | 'learned' | 'pack' | null} [source] */
  async countKnowledgeRecords(source = null) {
    return this.countRecords(source);
  }

  async updateReviewStatus(proposalId, status, { reviewedAt = new Date().toISOString() } = {}) {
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
    let updated;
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
    return updated;
  }

}
