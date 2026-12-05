import { normalizeSearchText, normalizeText } from '../../utils/textNormalization.js';
import { cosineSimilarity, embedTextOffline, getOfflineVectorKeys } from '../../engines/retrieval/offlineEmbedding.js';
import {
  createGenerationStores,
  GENERATION_ACTIVE_POINTER_KEY,
  GenerationKnowledgeRepository,
  GenerationLifecycleManager,
} from './generationIndexing.js';
import {
  createLegacyKnowledgeWriteTransaction,
  GENERATION_CUTOVER_KEY,
  isReservedKnowledgeMetadataKey,
} from './legacyKnowledgeWriteBarrier.js';

export const KNOWLEDGE_DB_NAME = 'demi-knowledge';
// Bump the IndexedDB epoch so pre-barrier tabs close and cannot reopen with v14 writers.
const KNOWLEDGE_DB_VERSION = 15;
export const KNOWLEDGE_METADATA_STORE = 'metadata';
export const KNOWLEDGE_RESTORE_STAGING_STORE = 'restoreStaging';
export const KNOWLEDGE_STORE = 'knowledge';
export const KNOWLEDGE_VERSIONS_STORE = 'knowledgeVersions';
export const KNOWLEDGE_REVIEWS_STORE = 'knowledgeReviews';
const KNOWLEDGE_BATCH_SIZE = 250;
const MAX_SEARCH_CANDIDATES_PER_TERM = 120;

let databasePromise;
let pretrainedEmbeddingMetadataPromise;
let generationBroadcastChannel = null;
const generationChangeListeners = new Set();

export function onGenerationChange(listener) {
  if (typeof listener !== 'function') throw new TypeError('listener must be a function.');
  generationChangeListeners.add(listener);
  return () => generationChangeListeners.delete(listener);
}

function attachGenerationBroadcastListener() {
  if (typeof BroadcastChannel === 'undefined' || generationBroadcastChannel) return;
  try {
    generationBroadcastChannel = new BroadcastChannel('demi-generation');
    generationBroadcastChannel.onmessage = (event) => {
      for (const listener of generationChangeListeners) {
        try { listener(event.data); } catch { /* listener failure must not break sync */ }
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

function emitGenerationBroadcast(message) {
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

export function requestResult(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('IndexedDB request failed.'));
  });
}

export function transactionResult(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.__legacyWriteBarrierError || transaction.error || new Error('IndexedDB transaction aborted.'));
    transaction.onerror = () => reject(transaction.__legacyWriteBarrierError || transaction.error || new Error('IndexedDB transaction failed.'));
  });
}

function abortTransactionSafely(transaction) {
  try {
    transaction.abort();
  } catch (error) {
    // An earlier request (for example, the migration barrier) may already
    // have aborted or completed this transaction. Do not surface a second
    // abort attempt as an unrelated browser page error.
    if (error?.name !== 'InvalidStateError') throw error;
  }
}

export function upgradeKnowledgeDatabase({
  database,
  transaction,
  oldVersion,
  stores,
  buildKnowledgeSearchFields,
  createKnowledgeVersion,
}) {
  let store;

  if (!database.objectStoreNames.contains(stores.knowledge)) {
    store = database.createObjectStore(stores.knowledge, {
      keyPath: ['source', 'id'],
    });
  } else {
    store = transaction.objectStore(stores.knowledge);
  }
  if (!database.objectStoreNames.contains(stores.metadata)) {
    database.createObjectStore(stores.metadata, { keyPath: 'key' });
  }
  const versions = database.objectStoreNames.contains(stores.versions)
    ? transaction.objectStore(stores.versions)
    : database.createObjectStore(stores.versions, {
        keyPath: ['source', 'recordId', 'versionId'],
      });
  if (!versions.indexNames.contains('sourceRecord')) {
    versions.createIndex('sourceRecord', ['source', 'recordId'], { unique: false });
  }
  if (!versions.indexNames.contains('recordId')) {
    versions.createIndex('recordId', 'recordId', { unique: false });
  }

  const reviews = database.objectStoreNames.contains(stores.reviews)
    ? transaction.objectStore(stores.reviews)
    : database.createObjectStore(stores.reviews, { keyPath: 'proposalId' });
  if (!reviews.indexNames.contains('status')) {
    reviews.createIndex('status', 'status', { unique: false });
  }
  if (!reviews.indexNames.contains('sourceRecord')) {
    reviews.createIndex('sourceRecord', ['source', 'recordId'], { unique: false });
  }
  if (database.objectStoreNames.contains(stores.restoreStaging) && oldVersion < 8) {
    database.deleteObjectStore(stores.restoreStaging);
  }
  if (!database.objectStoreNames.contains(stores.restoreStaging)) {
    database.createObjectStore(stores.restoreStaging, {
      keyPath: ['restoreId', 'source', 'id'],
    });
  }
  const restoreStaging = transaction.objectStore(stores.restoreStaging);
  if (!restoreStaging.indexNames.contains('restoreId')) {
    restoreStaging.createIndex('restoreId', 'restoreId', { unique: false });
  }

  if (!store.indexNames.contains('source')) {
    store.createIndex('source', 'source', { unique: false });
  }
  if (store.indexNames.contains('normalizedQuestion')) {
    store.deleteIndex('normalizedQuestion');
  }
  if (!store.indexNames.contains('normalizedQuestionSource')) {
    store.createIndex('normalizedQuestionSource', ['normalizedQuestion', 'source'], {
      unique: false,
    });
  }
  if (!store.indexNames.contains('normalizedAliases')) {
    store.createIndex('normalizedAliases', 'normalizedAliases', {
      unique: false,
      multiEntry: true,
    });
  }
  if (!store.indexNames.contains('tokens')) {
    store.createIndex('tokens', 'tokens', { unique: false, multiEntry: true });
  }
  if (!store.indexNames.contains('sourceTokenIds')) {
    store.createIndex('sourceTokenIds', 'sourceTokenIds', { unique: false, multiEntry: true });
  }
  if (!store.indexNames.contains('vectorKeys')) {
    store.createIndex('vectorKeys', 'vectorKeys', { unique: false, multiEntry: true });
  }
  if (!store.indexNames.contains('pretrainedVectorKeys')) {
    store.createIndex('pretrainedVectorKeys', 'pretrainedVectorKeys', { unique: false, multiEntry: true });
  }
  if (!store.indexNames.contains('categoryId')) {
    store.createIndex('categoryId', 'categoryId', { unique: false });
  }
  if (!store.indexNames.contains('packId')) {
    store.createIndex('packId', 'packId', { unique: false });
  }
  if (!store.indexNames.contains('status')) {
    store.createIndex('status', 'status', { unique: false });
  }

  if (oldVersion < 15) {
    createGenerationStores({ database, transaction });
  }

  if (oldVersion < 13) {
    const migration = store.openCursor();
    migration.onsuccess = () => {
      const cursor = migration.result;
      if (!cursor) return;
      const record = cursor.value;
      Object.assign(record, buildKnowledgeSearchFields(record));
      if (oldVersion < 12) {
        versions.put(createKnowledgeVersion(record, record.source, {
          versionId: 'baseline-v11',
          status: 'active',
        }));
      }
      cursor.update(record);
      cursor.continue();
    };
  }
}

function ensureIndexedDb() {
  if (typeof indexedDB === 'undefined') {
    throw new Error('Trình duyệt không hỗ trợ IndexedDB.');
  }
}

export function openKnowledgeDatabase() {
  ensureIndexedDb();
  if (databasePromise) return databasePromise;

  let pendingPromise;
  pendingPromise = new Promise((resolve, reject) => {
    const request = indexedDB.open(KNOWLEDGE_DB_NAME, KNOWLEDGE_DB_VERSION);
    let settled = false;

    const fail = (error) => {
      if (settled) return;
      settled = true;
      if (databasePromise === pendingPromise) databasePromise = undefined;
      reject(error);
    };

    request.onupgradeneeded = ({ oldVersion }) => {
      upgradeKnowledgeDatabase({
        database: request.result,
        transaction: request.transaction,
        oldVersion,
        stores: {
          knowledge: KNOWLEDGE_STORE,
          metadata: KNOWLEDGE_METADATA_STORE,
          restoreStaging: KNOWLEDGE_RESTORE_STAGING_STORE,
          versions: KNOWLEDGE_VERSIONS_STORE,
          reviews: KNOWLEDGE_REVIEWS_STORE,
        },
        buildKnowledgeSearchFields,
        createKnowledgeVersion,
      });
    };

    request.onsuccess = () => {
      const database = request.result;
      // A blocked request may still succeed later after another tab closes.
      // If its promise was already rejected, close this late connection.
      if (settled) {
        database.close();
        return;
      }

      settled = true;
      attachGenerationBroadcastListener();
      database.onversionchange = () => {
        closeGenerationBroadcastListener();
        database.close();
        if (databasePromise === pendingPromise) databasePromise = undefined;
      };
      resolve(database);
    };

    request.onerror = () => {
      fail(request.error || new Error('Không thể mở kho kiến thức IndexedDB.'));
    };

    request.onblocked = () => {
      fail(new Error('Không thể nâng cấp kho kiến thức vì một tab khác đang sử dụng phiên bản cũ.'));
    };
  });

  databasePromise = pendingPromise;
  return pendingPromise;
}

function uniqueStrings(values, maxItems = 100) {
  if (!Array.isArray(values)) return [];
  return [...new Set(values
    .filter((value) => typeof value === 'string')
    .map((value) => value.trim())
    .filter(Boolean))].slice(0, maxItems);
}

function buildKnowledgeSearchFields(record) {
  const aliases = uniqueStrings([
    ...(Array.isArray(record.aliases) ? record.aliases : []),
    ...(Array.isArray(record.keywords) ? record.keywords : []),
  ], 100);
  const normalizedQuestion = normalizeText(record.question || '');
  const normalizedAliases = uniqueStrings(
    aliases.map(normalizeText).filter((value) => value && value !== normalizedQuestion),
    100
  );
  const tokenText = [
    record.question || '',
    record.answer || '',
    ...aliases,
    record.title || '',
    ...(Array.isArray(record.tags) ? record.tags : []),
  ].join(' ');
  const tokens = uniqueStrings([
    ...normalizeText(tokenText).split(' '),
    ...normalizeSearchText(tokenText).split(' '),
  ].filter(Boolean), 160);

  return {
    normalizedQuestion,
    normalizedAliases,
    tokens,
    sourceTokenIds: tokens.map((token) =>
      record.source + '|' + token + '|' + encodeURIComponent(record.id)
    ),
    vectorKeys: getOfflineVectorKeys([
      record.question || '',
      record.answer || '',
      ...aliases,
    ].join(' ')),
  };
}

function canonicalize(value) {
  if (Array.isArray(value)) return value.map(canonicalize);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(
    Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])
  );
}

function versionSnapshot(record) {
  const derivedFields = new Set([
    'normalizedQuestion',
    'normalizedAliases',
    'tokens',
    'sourceTokenIds',
    'vectorKeys',
    'pretrainedVector',
    'pretrainedEmbedding',
    'updatedAt',
  ]);
  return canonicalize(Object.fromEntries(
    Object.entries(record).filter(([key]) => !derivedFields.has(key))
  ));
}

function createKnowledgeVersion(record, source, {
  versionId = globalThis.crypto?.randomUUID?.() ||
    `version-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`,
  status = 'active',
  basedOnVersionId,
  recordedAt,
} = {}) {
  const now = new Date().toISOString();
  return {
    source,
    recordId: record.id,
    versionId,
    content: versionSnapshot(record),
    createdAt: typeof record.createdAt === 'string'
      ? record.createdAt
      : (typeof record.updatedAt === 'string' ? record.updatedAt : now),
    recordedAt: recordedAt || now,
    status,
    ...(basedOnVersionId ? { basedOnVersionId } : {}),
  };
}

function getNextVersionTimestamp(versions) {
  const latestTimestamp = versions.reduce((latest, version) => {
    const timestamp = Date.parse(version.recordedAt || '');
    return Number.isFinite(timestamp) ? Math.max(latest, timestamp) : latest;
  }, 0);
  return new Date(Math.max(Date.now(), latestTimestamp + 1)).toISOString();
}

function queueVersionChange(versionStore, existingVersions, current, next, source) {
  const currentSignature = current ? JSON.stringify(versionSnapshot(current)) : null;
  const nextContent = versionSnapshot(next);
  const nextSignature = JSON.stringify(nextContent);
  let baseVersion = currentSignature
    ? existingVersions.find((version) => JSON.stringify(version.content) === currentSignature)
    : null;

  if (current && !baseVersion) {
    baseVersion = createKnowledgeVersion(current, source, {
      status: 'superseded',
      recordedAt: getNextVersionTimestamp(existingVersions),
    });
    versionStore.put(baseVersion);
    existingVersions.push(baseVersion);
  }

  if (currentSignature === nextSignature) return;
  for (const version of existingVersions) {
    if (version.status === 'active') {
      versionStore.put({ ...version, status: 'superseded' });
    }
  }
  versionStore.put(createKnowledgeVersion(next, source, {
    basedOnVersionId: baseVersion?.versionId,
    recordedAt: getNextVersionTimestamp(existingVersions),
  }));
}

export function normalizeKnowledgeRecord(record, source = 'pack') {
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('Bản ghi kiến thức phải là một object.');
  }

  const rawId = typeof record.id === 'string' ? record.id.trim() : '';
  if (!rawId) throw new Error('Bản ghi kiến thức cần ID không được để trống.');
  const packId = source === 'pack' && typeof record.packId === 'string' ? record.packId : null;
  const packPrefix = packId ? `${packId}:` : '';
  const id = source === 'pack' && packId
    ? (rawId.startsWith(packPrefix) ? rawId : `${packId}:${rawId}`)
    : rawId;
  const question = typeof record.question === 'string' && record.question.trim()
    ? record.question.trim()
    : (typeof record.title === 'string' && record.title.trim()
      ? record.title.trim()
      : (Array.isArray(record.keywords) ? record.keywords.join(' ').trim() : ''));
  const answer = typeof record.answer === 'string'
    ? record.answer.trim()
    : (typeof record.content === 'string' ? record.content.trim() : '');

  if (!id || id.length > 160) {
    throw new Error('Bản ghi kiến thức cần ID hợp lệ (tối đa 160 ký tự).');
  }
  if (!question || question.length > 5000) {
    throw new Error(`Bản ghi "${id}" cần câu hỏi hoặc tiêu đề (tối đa 5.000 ký tự).`);
  }
  if (!answer || answer.length > 100000) {
    throw new Error(`Bản ghi "${id}" cần nội dung trả lời (tối đa 100.000 ký tự).`);
  }
  if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }

  const aliases = uniqueStrings([
    ...(Array.isArray(record.aliases) ? record.aliases : []),
    ...(Array.isArray(record.keywords) ? record.keywords : []),
  ], 100);
  const searchFields = buildKnowledgeSearchFields({
    ...record,
    id,
    source,
    question,
    answer,
    aliases,
  });

  return {
    ...record,
    id,
    source,
    packId,
    question,
    answer,
    keywords: uniqueStrings(record.keywords || aliases, 100),
    aliases,
    ...searchFields,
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

function getPretrainedEmbeddingInput(record) {
  return [
    record.question,
    record.answer,
    ...(Array.isArray(record.aliases) ? record.aliases : []),
    ...(Array.isArray(record.keywords) ? record.keywords : []),
  ].join(' ');
}

/**
 * Merge derived embedding fields into the latest stored record only when the
 * text used to calculate the vector is still current. Never write a stale
 * snapshot over user-authored fields.
 */
export function mergePretrainedEmbeddingIntoCurrentRecord(current, indexedSnapshot, embeddingFields) {
  if (!current || !indexedSnapshot ||
    getPretrainedEmbeddingInput(current) !== getPretrainedEmbeddingInput(indexedSnapshot)) {
    return null;
  }
  return { ...current, ...embeddingFields };
}

async function addCachedPretrainedEmbeddings(records, knownMetadata = null) {
  try {
    const metadata = knownMetadata || await getPretrainedEmbeddingMetadata();
    if (!metadata?.ready) return;
    const embedding = await import('../../engines/retrieval/pretrainedEmbedding.js');
    const vectors = await embedding.embedTextsPretrained(records.map((record) => [
      record.question,
      record.answer,
      ...(record.aliases || []),
      ...(record.keywords || []),
    ].join(' ')));
    if (!vectors) return;
    for (let index = 0; index < records.length; index += 1) {
      const vector = vectors[index];
      records[index].pretrainedEmbedding = embedding.quantizePretrainedEmbedding(vector);
      records[index].pretrainedVectorKeys = embedding.pretrainedEmbeddingKeys(vector);
      records[index].pretrainedEmbeddingVersion = embedding.PRETRAINED_EMBEDDING_VERSION;
    }
  } catch {
    // The deterministic lexical/subword index remains available when the
    // pretrained model has not been downloaded or browser cache is unavailable.
  }
}

async function addCachedPretrainedEmbeddingsInBatches(records, batchSize = 16) {
  const metadata = await getPretrainedEmbeddingMetadata();
  if (!metadata?.ready) return;
  for (let offset = 0; offset < records.length; offset += batchSize) {
    await addCachedPretrainedEmbeddings(records.slice(offset, offset + batchSize), metadata);
  }
}

/**
 * Writes records in bounded transactions. Use conflictPolicy="skip" when
 * retrying imports so committed batches and concurrent user records survive.
 * @param {Array<Record<string, unknown>>} records
 * @param {{
 *   source?: string,
 *   batchSize?: number,
 *   conflictPolicy?: 'replace' | 'skip',
 *   onProgress?: (progress: {
 *     written: number,
 *     skipped: number,
 *     total: number,
 *     batchesCompleted: number,
 *     nextOffset: number,
 *   }) => void | Promise<void>,
 * }} [options]
 */
async function readGenerationRouting(database, {
  bypassGenerationRouting = false,
  expectedGenerationId = null,
  expectedPointerRevision = null,
} = {}) {
  if (bypassGenerationRouting || !database.objectStoreNames.contains(KNOWLEDGE_METADATA_STORE)) {
    return { active: false, cutover: { mode: 'legacy', activeGenerationId: null, dualWriteLegacy: false }, pointer: null };
  }
  const tx = database.transaction(KNOWLEDGE_METADATA_STORE, 'readonly');
  const done = transactionResult(tx);
  const store = tx.objectStore(KNOWLEDGE_METADATA_STORE);
  const [cutoverEntry, pointer] = await Promise.all([
    requestResult(store.get(GENERATION_CUTOVER_KEY)),
    requestResult(store.get(GENERATION_ACTIVE_POINTER_KEY)),
  ]);
  await done;
  const cutover = cutoverEntry?.value || { mode: 'legacy', activeGenerationId: null, dualWriteLegacy: false };
  if (cutover.mode !== 'generation' || !pointer?.generationId) {
    return { active: false, cutover, pointer: pointer || null };
  }
  if (expectedGenerationId != null && pointer.generationId !== expectedGenerationId) {
    const error = new Error(`Active generation changed (expected ${expectedGenerationId}, got ${pointer.generationId}).`);
    error.code = 'GENERATION_CHANGED';
    throw error;
  }
  if (expectedPointerRevision != null && pointer.revision !== expectedPointerRevision) {
    const error = new Error(`Active generation snapshot changed (expected revision ${expectedPointerRevision}, got ${pointer.revision}).`);
    error.code = 'GENERATION_CHANGED';
    throw error;
  }
  const pinRevision = expectedPointerRevision ?? pointer.revision;
  return {
    active: true,
    cutover,
    pointer,
    readRepo: new GenerationKnowledgeRepository(database, pointer.generationId, {
      metadataStore: KNOWLEDGE_METADATA_STORE,
      expectedPointerRevision: pinRevision,
    }),
    writeRepo: new GenerationKnowledgeRepository(database, pointer.generationId, {
      metadataStore: KNOWLEDGE_METADATA_STORE,
      allowActiveWrites: true,
      expectedPointerRevision: pointer.revision,
    }),
  };
}

export async function putKnowledgeRecords(records, {
  source = 'pack',
  batchSize = KNOWLEDGE_BATCH_SIZE,
  conflictPolicy = 'replace',
  onProgress,
  bypassGenerationRouting = false,
} = {}) {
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

  const normalized = records.map((record) => normalizeKnowledgeRecord(record, source));
  const ids = new Set();
  for (const record of normalized) {
    if (ids.has(record.id)) {
      throw new Error(`ID bị trùng trong dữ liệu: ${record.id}.`);
    }
    ids.add(record.id);
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.putRecords(normalized, {
      source,
      batchSize,
      conflictPolicy,
      onProgress,
    });
    if (routing.cutover.dualWriteLegacy) {
      await mirrorGenerationSourceToLegacy(database, routing.writeRepo, source);
    }
    return result;
  }

  const pretrainedMetadata = await getPretrainedEmbeddingMetadata();
  let written = 0;
  let skipped = 0;
  let batches = 0;

  for (let offset = 0; offset < normalized.length; offset += batchSize) {
    const batch = normalized.slice(offset, offset + batchSize);
    if (pretrainedMetadata?.ready) await addCachedPretrainedEmbeddings(batch, pretrainedMetadata);
    const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE], {
      journalMutation: { op: 'putRecords', records: batch, source, conflictPolicy },
    });
    const completed = transactionResult(transaction);
    const store = transaction.objectStore(KNOWLEDGE_STORE);
    let batchWritten = 0;
    let batchSkipped = 0;

    if (conflictPolicy === 'replace') {
      for (const record of batch) {
        const request = store.put(record);
        request.onsuccess = () => { batchWritten += 1; };
        request.onerror = () => abortTransactionSafely(transaction);
      }
    } else {
      for (const record of batch) {
        const lookup = store.get([record.source, record.id]);
        lookup.onsuccess = () => {
          if (lookup.result) {
            batchSkipped += 1;
            return;
          }
          const write = store.add(record);
          write.onsuccess = () => { batchWritten += 1; };
          write.onerror = () => abortTransactionSafely(transaction);
        };
        lookup.onerror = () => abortTransactionSafely(transaction);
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
        total: normalized.length,
        batchesCompleted: batches,
        nextOffset: offset + batch.length,
      });
    }
  }

  return { written, skipped, batches };
}

export async function getKnowledgeRecordsByIds(ids, { source = 'learned', bypassGenerationRouting = false } = {}) {
  if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }
  if (!Array.isArray(ids) || ids.some((id) => typeof id !== 'string' || !id.trim())) {
    throw new TypeError('Danh sách ID kiến thức không hợp lệ.');
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    return routing.readRepo.getKnowledgeRecordsByIds(ids, { source });
  }

  const uniqueIds = [...new Set(ids)];
  const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  const records = await Promise.all(uniqueIds.map((id) =>
    requestResult(store.get([source, id]))
  ));
  await completed;
  return records.filter(Boolean);
}

export async function getKnowledgeMetadata(key) {
  if (typeof key !== 'string' || !key.trim()) {
    throw new TypeError('Khóa metadata không hợp lệ.');
  }
  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(KNOWLEDGE_METADATA_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const request = transaction.objectStore(KNOWLEDGE_METADATA_STORE).get(key);
  const value = await requestResult(request);
  await completed;
  return value?.value;
}

async function getPretrainedEmbeddingMetadata() {
  pretrainedEmbeddingMetadataPromise ??= getKnowledgeMetadata('pretrained-embedding-v1').catch(() => null);
  return pretrainedEmbeddingMetadataPromise;
}

export async function setKnowledgeMetadata(key, value) {
  if (typeof key !== 'string' || !key.trim()) {
    throw new TypeError('Khóa metadata không hợp lệ.');
  }
  if (isReservedKnowledgeMetadataKey(key)) {
    throw new Error(`Metadata key "${key}" is reserved for database lifecycle management.`);
  }
  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(KNOWLEDGE_METADATA_STORE, 'readwrite');
  const completed = transactionResult(transaction);
  transaction.objectStore(KNOWLEDGE_METADATA_STORE).put({
    key,
    value,
    updatedAt: new Date().toISOString(),
  });
  await completed;
  if (key === 'pretrained-embedding-v1') pretrainedEmbeddingMetadataPromise = Promise.resolve(value);
  return true;
}


/**
 * Mirror the exact generation snapshot for one record into legacy stores.
 * Preserve generation-created IDs and timestamps rather than replaying a
 * mutation that would manufacture divergent history.
 */
async function mirrorGenerationRecordToLegacy(database, repo, source, recordId) {
  const [generationRecord, versions, allReviews] = await Promise.all([
    repo.getRecord(source, recordId),
    repo.getVersions(source, recordId),
    repo.getReviewProposals({}),
  ]);
  const reviews = allReviews.filter((proposal) => proposal.source === source && proposal.recordId === recordId);
  const transaction = createLegacyKnowledgeWriteTransaction(database, [
    KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE, KNOWLEDGE_REVIEWS_STORE,
  ], { journalMutation: { op: 'untracked_legacy_tx' } });
  const completed = transactionResult(transaction);
  const recordsStore = transaction.objectStore(KNOWLEDGE_STORE);
  const versionsStore = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const reviewsStore = transaction.objectStore(KNOWLEDGE_REVIEWS_STORE);
  if (generationRecord) {
    const legacyRecord = { ...generationRecord };
    delete legacyRecord.generationId;
    recordsStore.put(legacyRecord);
  } else {
    recordsStore.delete([source, recordId]);
  }
  const oldVersions = versionsStore.index('sourceRecord').getAllKeys([source, recordId]);
  oldVersions.onsuccess = () => {
    for (const key of oldVersions.result) versionsStore.delete(key);
    for (const version of versions) {
      const legacyVersion = { ...version };
      delete legacyVersion.generationId;
      versionsStore.put(legacyVersion);
    }
  };
  oldVersions.onerror = () => abortTransactionSafely(transaction);
  const oldReviews = reviewsStore.index('sourceRecord').getAllKeys([source, recordId]);
  oldReviews.onsuccess = () => {
    for (const key of oldReviews.result) reviewsStore.delete(key);
    for (const proposal of reviews) {
      const legacyProposal = { ...proposal };
      delete legacyProposal.generationId;
      reviewsStore.put(legacyProposal);
    }
  };
  oldReviews.onerror = () => abortTransactionSafely(transaction);
  await completed;
}

/** Reconcile a complete source while leaving all other sources untouched. */
async function mirrorGenerationSourceToLegacy(database, repo, source) {
  const generationRecords = [];
  let afterId = null;
  while (true) {
    const page = await repo.getPage({ source, afterId, limit: 200, approvedOnly: false });
    generationRecords.push(...page.records);
    if (!page.hasMore || !page.nextCursor) break;
    afterId = page.nextCursor;
  }
  const generationVersions = [];
  let afterVersionKey = null;
  while (true) {
    const page = await repo.getVersionPage({ afterKey: afterVersionKey, limit: 500 });
    generationVersions.push(...page.records.filter((item) => item.source === source));
    if (!page.hasMore || !page.nextCursor) break;
    afterVersionKey = page.nextCursor;
  }
  const generationReviews = [];
  let afterReviewId = null;
  while (true) {
    const page = await repo.getReviewPage({ afterId: afterReviewId, limit: 500 });
    generationReviews.push(...page.records.filter((item) => item.source === source));
    if (!page.hasMore || !page.nextCursor) break;
    afterReviewId = page.nextCursor;
  }
  const transaction = createLegacyKnowledgeWriteTransaction(database, [
    KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE, KNOWLEDGE_REVIEWS_STORE,
  ], { journalMutation: { op: 'untracked_legacy_tx' } });
  const completed = transactionResult(transaction);
  const recordsStore = transaction.objectStore(KNOWLEDGE_STORE);
  const versionsStore = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const reviewsStore = transaction.objectStore(KNOWLEDGE_REVIEWS_STORE);
  const currentRecords = recordsStore.index('source').getAll(source);
  currentRecords.onsuccess = () => {
    const oldRows = currentRecords.result;
    const ids = new Set([...oldRows.map((item) => item.id), ...generationRecords.map((item) => item.id)]);
    for (const record of oldRows) recordsStore.delete([source, record.id]);
    for (const record of generationRecords) {
      const legacyRecord = { ...record };
      delete legacyRecord.generationId;
      recordsStore.put(legacyRecord);
    }
    for (const recordId of ids) {
      const oldVersions = versionsStore.index('sourceRecord').getAllKeys([source, recordId]);
      oldVersions.onsuccess = () => {
        for (const key of oldVersions.result) versionsStore.delete(key);
        for (const version of generationVersions.filter((item) => item.recordId === recordId)) {
          const legacyVersion = { ...version };
          delete legacyVersion.generationId;
          versionsStore.put(legacyVersion);
        }
      };
      oldVersions.onerror = () => abortTransactionSafely(transaction);
      const oldReviews = reviewsStore.index('sourceRecord').getAllKeys([source, recordId]);
      oldReviews.onsuccess = () => {
        for (const key of oldReviews.result) reviewsStore.delete(key);
        for (const proposal of generationReviews.filter((item) => item.recordId === recordId)) {
          const legacyProposal = { ...proposal };
          delete legacyProposal.generationId;
          reviewsStore.put(legacyProposal);
        }
      };
      oldReviews.onerror = () => abortTransactionSafely(transaction);
    }
  };
  currentRecords.onerror = () => abortTransactionSafely(transaction);
  await completed;
}

export async function putKnowledgeRecord(record, { source = 'learned', bypassGenerationRouting = false } = {}) {
  const normalized = normalizeKnowledgeRecord(record, source);
  await addCachedPretrainedEmbeddings([normalized]);
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const written = await routing.writeRepo.putKnowledgeRecord(normalized, { source });
    if (routing.cutover.dualWriteLegacy) {
      await mirrorGenerationRecordToLegacy(database, routing.writeRepo, source, normalized.id);
    }
    return written;
  }

  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE], {
    journalMutation: { op: 'putRecord', record: normalized, source },
  });
  const completed = transactionResult(transaction);
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  const versions = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const currentRequest = store.get([source, normalized.id]);
  currentRequest.onsuccess = () => {
    const current = currentRequest.result || null;
    const versionsRequest = versions.index('sourceRecord').getAll([source, normalized.id]);
    versionsRequest.onsuccess = () => {
      queueVersionChange(versions, versionsRequest.result, current, normalized, source);
      store.put(normalized);
    };
    versionsRequest.onerror = () => abortTransactionSafely(transaction);
  };
  currentRequest.onerror = () => abortTransactionSafely(transaction);
  await completed;
  return normalized;
}

export async function getKnowledgeVersions(recordId, { source = 'learned', bypassGenerationRouting = false } = {}) {
  if (typeof recordId !== 'string' || !recordId.trim()) {
    throw new TypeError('ID kiến thức cần xem phiên bản không hợp lệ.');
  }
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    return routing.readRepo.getKnowledgeVersions(recordId, { source });
  }
  const transaction = database.transaction(KNOWLEDGE_VERSIONS_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const request = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE)
    .index('sourceRecord').getAll([source, recordId]);
  const versions = await requestResult(request);
  await completed;
  return versions.sort((left, right) => left.recordedAt.localeCompare(right.recordedAt));
}

export async function getKnowledgeVersionPage({
  afterKey = null,
  limit = 200,
  expectedGenerationId = null,
  expectedPointerRevision = null,
  bypassGenerationRouting = false,
} = {}) {
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
    (afterKey !== null && (!Array.isArray(afterKey) || afterKey.length !== 3 ||
      afterKey.some((part) => typeof part !== 'string')))) {
    throw new RangeError('Trang phiên bản kiến thức không hợp lệ.');
  }
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, {
    bypassGenerationRouting,
    expectedGenerationId,
    expectedPointerRevision,
  });
  if (routing.active) {
    return routing.readRepo.getVersionPage({ afterKey, limit });
  }

  const transaction = database.transaction(KNOWLEDGE_VERSIONS_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const store = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const range = afterKey ? IDBKeyRange.lowerBound(afterKey, true) : undefined;
  const request = store.openCursor(range);
  const records = [];
  let nextCursor = null;
  let hasMore = false;
  const cursorDone = new Promise((resolve, reject) => {
    request.onsuccess = () => {
      const cursor = request.result;
      if (!cursor) {
        resolve();
        return;
      }
      if (records.length === limit) {
        hasMore = true;
        resolve();
        return;
      }
      records.push(cursor.value);
      nextCursor = cursor.primaryKey;
      cursor.continue();
    };
    request.onerror = () => reject(request.error || new Error('Không thể đọc trang phiên bản.'));
  });
  await Promise.all([cursorDone, completed]);
  return { records, nextCursor, hasMore };
}

export async function getKnowledgeReviewProposals({ status = 'pending_review', bypassGenerationRouting = false } = {}) {
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    return routing.readRepo.getKnowledgeReviewProposals({ status });
  }
  const transaction = database.transaction(KNOWLEDGE_REVIEWS_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const request = transaction.objectStore(KNOWLEDGE_REVIEWS_STORE).index('status').getAll(status);
  const proposals = await requestResult(request);
  await completed;
  return proposals.sort((left, right) => left.createdAt.localeCompare(right.createdAt));
}

export async function getKnowledgeReviewPage({
  afterId = null,
  limit = 200,
  expectedGenerationId = null,
  expectedPointerRevision = null,
  bypassGenerationRouting = false,
} = {}) {
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000 ||
    (afterId !== null && typeof afterId !== 'string')) {
    throw new RangeError('Trang đề xuất rà soát không hợp lệ.');
  }
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, {
    bypassGenerationRouting,
    expectedGenerationId,
    expectedPointerRevision,
  });
  if (routing.active) {
    return routing.readRepo.getReviewPage({ afterId, limit });
  }

  const transaction = database.transaction(KNOWLEDGE_REVIEWS_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const range = afterId ? IDBKeyRange.lowerBound(afterId, true) : undefined;
  const request = transaction.objectStore(KNOWLEDGE_REVIEWS_STORE).openCursor(range);
  const records = [];
  let nextCursor = null;
  let hasMore = false;
  const cursorDone = new Promise((resolve, reject) => {
    request.onsuccess = () => {
      const cursor = request.result;
      if (!cursor) {
        resolve();
        return;
      }
      if (records.length === limit) {
        hasMore = true;
        resolve();
        return;
      }
      records.push(cursor.value);
      nextCursor = cursor.primaryKey;
      cursor.continue();
    };
    request.onerror = () => reject(request.error || new Error('Không thể đọc trang đề xuất rà soát.'));
  });
  await Promise.all([cursorDone, completed]);
  return { records, nextCursor, hasMore };
}

/**
 * @param {{ versions?: Record<string, unknown>[], reviews?: Record<string, unknown>[] }} [history]
 */
export async function mergeKnowledgeHistory({ versions = [], reviews = [], bypassGenerationRouting = false } = {}) {
  const validVersions = Array.isArray(versions) && versions.every((version) =>
    version && typeof version.source === 'string' &&
    typeof version.recordId === 'string' && typeof version.versionId === 'string'
  );
  const validReviews = Array.isArray(reviews) && reviews.every((proposal) =>
    proposal && typeof proposal.proposalId === 'string'
  );
  if (!validVersions || !validReviews) {
    throw new TypeError('Lịch sử kiến thức trong backup không hợp lệ.');
  }
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.mergeKnowledgeHistory({ versions, reviews });
    if (routing.cutover.dualWriteLegacy) {
      for (const source of ['bundled', 'custom', 'learned', 'pack']) {
        await mirrorGenerationSourceToLegacy(database, routing.writeRepo, source);
      }
    }
    return result;
  }

  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_VERSIONS_STORE, KNOWLEDGE_REVIEWS_STORE], {
    journalMutation: { op: 'mergeHistory', versions, reviews },
  });
  const completed = transactionResult(transaction);
  const versionStore = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const reviewStore = transaction.objectStore(KNOWLEDGE_REVIEWS_STORE);
  for (const version of versions) {
    const key = [version.source, version.recordId, version.versionId];
    const request = versionStore.get(key);
    request.onsuccess = () => {
      const existing = request.result;
      if (!existing) versionStore.add(version);
      else if (JSON.stringify(existing) !== JSON.stringify(version)) abortTransactionSafely(transaction);
    };
  }
  for (const proposal of reviews) {
    const request = reviewStore.get(proposal.proposalId);
    request.onsuccess = () => {
      const existing = request.result;
      if (!existing) reviewStore.add(proposal);
    };
  }
  await completed;
  return true;
}

/**
 * @param {{ recordId: string, source?: string, proposedRecord: Record<string, unknown>, similarity?: number, bypassGenerationRouting?: boolean }} input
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
  bypassGenerationRouting = false,
}) {
  if (typeof recordId !== 'string' || !recordId.trim()) {
    throw new TypeError('ID kiến thức cần rà soát không hợp lệ.');
  }
  const proposed = normalizeKnowledgeRecord({ ...proposedRecord, id: recordId }, source);
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const proposal = await routing.writeRepo.createReviewProposal({ recordId, source, proposedRecord, similarity });
    if (routing.cutover.dualWriteLegacy) {
      await mirrorGenerationRecordToLegacy(database, routing.writeRepo, source, recordId);
    }
    return proposal;
  }

  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE, KNOWLEDGE_REVIEWS_STORE], {
    journalMutation: { op: 'createReviewProposal', source, recordId },
  });
  const completed = transactionResult(transaction);
  const knowledge = transaction.objectStore(KNOWLEDGE_STORE);
  const versions = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const reviews = transaction.objectStore(KNOWLEDGE_REVIEWS_STORE);
  const currentRequest = knowledge.get([source, recordId]);
  let createdProposal;

  currentRequest.onsuccess = () => {
    const current = currentRequest.result;
    if (!current) {
      abortTransactionSafely(transaction);
      return;
    }
    const versionsRequest = versions.index('sourceRecord').getAll([source, recordId]);
    versionsRequest.onsuccess = () => {
      let base = versionsRequest.result.find((version) =>
        JSON.stringify(version.content) === JSON.stringify(versionSnapshot(current))
      );
      if (!base) {
        base = createKnowledgeVersion(current, source);
        versions.put(base);
      }
      const proposal = {
        proposalId: `review-${globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`}`,
        source,
        recordId,
        originalRecord: current,
        proposedRecord: proposed,
        basedOnVersionId: base.versionId,
        similarity: Number.isFinite(similarity) ? similarity : null,
        status: 'pending_review',
        createdAt: new Date().toISOString(),
      };
      reviews.add(proposal);
      createdProposal = proposal;
    };
    versionsRequest.onerror = () => abortTransactionSafely(transaction);
  };
  currentRequest.onerror = () => abortTransactionSafely(transaction);
  await completed;
  return createdProposal;
}

/**
 * @returns {Promise<
 *   { status: 'rejected' | 'stale' } |
 *   { status: 'accepted', record: Record<string, unknown> } |
 *   undefined
 * >}
 */
export async function resolveKnowledgeReviewProposal(proposalId, decision, { bypassGenerationRouting = false } = {}) {
  if (typeof proposalId !== 'string' || !proposalId.trim() ||
    !['accept', 'reject'].includes(decision)) {
    throw new TypeError('Quyết định rà soát kiến thức không hợp lệ.');
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const proposal = (await routing.writeRepo.getReviewProposals({}))
      .find((item) => item.proposalId === proposalId);
    const resolution = await routing.writeRepo.resolveKnowledgeReviewProposal(proposalId, decision);
    if (routing.cutover.dualWriteLegacy && proposal) {
      await mirrorGenerationRecordToLegacy(database, routing.writeRepo, proposal.source, proposal.recordId);
    }
    return resolution;
  }

  let acceptedRecord = null;
  let proposalMeta = null;
  if (decision === 'accept') {
    const readTransaction = database.transaction(KNOWLEDGE_REVIEWS_STORE, 'readonly');
    const readCompleted = transactionResult(readTransaction);
    const proposal = await requestResult(
      readTransaction.objectStore(KNOWLEDGE_REVIEWS_STORE).get(proposalId)
    );
    await readCompleted;
    if (!proposal || proposal.status !== 'pending_review') {
      throw new Error('Đề xuất không còn chờ rà soát.');
    }
    proposalMeta = { source: proposal.source, recordId: proposal.recordId };
    acceptedRecord = normalizeKnowledgeRecord({
      ...proposal.proposedRecord,
      status: 'approved',
      updatedAt: new Date().toISOString(),
    }, proposal.source);
    await addCachedPretrainedEmbeddings([acceptedRecord]);
  }

  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE, KNOWLEDGE_REVIEWS_STORE], {
    journalMutation: { op: 'resolveReviewProposal', proposalId, decision, ...(proposalMeta || {}) },
  });
  const completed = transactionResult(transaction);
  const knowledge = transaction.objectStore(KNOWLEDGE_STORE);
  const versions = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const reviews = transaction.objectStore(KNOWLEDGE_REVIEWS_STORE);
  const proposalRequest = reviews.get(proposalId);
  let resolution;

  proposalRequest.onsuccess = () => {
    const proposal = proposalRequest.result;
    if (!proposal || proposal.status !== 'pending_review') {
      abortTransactionSafely(transaction);
      return;
    }
    if (decision === 'reject') {
      reviews.put({ ...proposal, status: 'rejected', reviewedAt: new Date().toISOString() });
      resolution = { status: 'rejected' };
      return;
    }

    const currentRequest = knowledge.get([proposal.source, proposal.recordId]);
    currentRequest.onsuccess = () => {
      const current = currentRequest.result;
      if (!current ||
        JSON.stringify(versionSnapshot(current)) !== JSON.stringify(versionSnapshot(proposal.originalRecord))) {
        reviews.put({
          ...proposal,
          status: 'stale',
          reviewedAt: new Date().toISOString(),
        });
        resolution = { status: 'stale' };
        return;
      }
      const versionsRequest = versions.index('sourceRecord').getAll([proposal.source, proposal.recordId]);
      versionsRequest.onsuccess = () => {
        queueVersionChange(
          versions,
          versionsRequest.result,
          current,
          acceptedRecord,
          proposal.source
        );
        knowledge.put(acceptedRecord);
        reviews.put({ ...proposal, status: 'accepted', reviewedAt: new Date().toISOString() });
        resolution = { status: 'accepted', record: acceptedRecord };
      };
      versionsRequest.onerror = () => abortTransactionSafely(transaction);
    };
    currentRequest.onerror = () => abortTransactionSafely(transaction);
  };
  proposalRequest.onerror = () => abortTransactionSafely(transaction);
  await completed;
  return resolution;
}

export async function deleteKnowledgeRecord(id, { source = 'learned', bypassGenerationRouting = false } = {}) {
  if (typeof id !== 'string' || !id.trim()) {
    throw new TypeError('ID kiến thức cần xóa không hợp lệ.');
  }
  if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.deleteKnowledgeRecord(id, { source });
    if (routing.cutover.dualWriteLegacy) {
      await mirrorGenerationRecordToLegacy(database, routing.writeRepo, source, id);
    }
    return result;
  }

  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE], {
    journalMutation: { op: 'deleteRecord', source, recordId: id },
  });
  const completed = transactionResult(transaction);
  const knowledge = transaction.objectStore(KNOWLEDGE_STORE);
  const versions = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const currentRequest = knowledge.get([source, id]);
  currentRequest.onsuccess = () => {
    knowledge.delete([source, id]);
    const versionsRequest = versions.index('sourceRecord').getAll([source, id]);
    versionsRequest.onsuccess = () => {
      for (const version of versionsRequest.result) {
        if (version.status === 'active') {
          versions.put({ ...version, status: 'superseded' });
        }
      }
    };
    versionsRequest.onerror = () => abortTransactionSafely(transaction);
  };
  currentRequest.onerror = () => abortTransactionSafely(transaction);
  await completed;
  return true;
}

export async function replaceKnowledgeSource(source, records, { bypassGenerationRouting = false } = {}) {
  if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }
  if (!Array.isArray(records)) {
    throw new TypeError('Danh sách kiến thức phải là một mảng.');
  }

  const normalized = records.map((record) => normalizeKnowledgeRecord(record, source));
  const ids = new Set();
  for (const record of normalized) {
    if (ids.has(record.id)) throw new Error(`ID bị trùng trong nguồn ${source}: ${record.id}.`);
    ids.add(record.id);
  }
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.replaceKnowledgeSource(source, normalized);
    if (routing.cutover.dualWriteLegacy) {
      await mirrorGenerationSourceToLegacy(database, routing.writeRepo, source);
    }
    return result;
  }

  await addCachedPretrainedEmbeddingsInBatches(normalized);
  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE], {
    journalMutation: { op: 'replaceSource', source, records: normalized },
  });
  const completed = transactionResult(transaction);
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  const versions = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const recordsRequest = store.index('source').getAll(IDBKeyRange.only(source));

  recordsRequest.onsuccess = () => {
    const currentById = new Map(recordsRequest.result.map((record) => [record.id, record]));
    const nextById = new Map(normalized.map((record) => [record.id, record]));
    const recordIds = new Set([...currentById.keys(), ...nextById.keys()]);

    for (const current of recordsRequest.result) store.delete([source, current.id]);
    for (const id of recordIds) {
      const current = currentById.get(id) || null;
      const next = nextById.get(id) || null;
      const versionRequest = versions.index('sourceRecord').getAll([source, id]);
      versionRequest.onsuccess = () => {
        if (next) {
          queueVersionChange(versions, versionRequest.result, current, next, source);
          store.put(next);
          return;
        }
        for (const version of versionRequest.result) {
          if (version.status === 'active') {
            versions.put({ ...version, status: 'superseded' });
          }
        }
      };
      versionRequest.onerror = () => abortTransactionSafely(transaction);
    }
  };
  recordsRequest.onerror = () => abortTransactionSafely(transaction);

  await completed;
  return { written: normalized.length };
}

export async function replaceKnowledgePack(packId, records, { bypassGenerationRouting = false } = {}) {
  if (typeof packId !== 'string' || !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(packId)) {
    throw new Error('Mã gói kiến thức không hợp lệ.');
  }
  if (!Array.isArray(records)) {
    throw new TypeError('Danh sách bản ghi trong gói phải là một mảng.');
  }

  const normalized = records.map((record) =>
    normalizeKnowledgeRecord({ ...record, packId }, 'pack')
  );
  const ids = new Set();
  for (const record of normalized) {
    if (ids.has(record.id)) throw new Error(`ID bị trùng trong gói kiến thức: ${record.id}.`);
    ids.add(record.id);
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.replaceKnowledgePack(packId, records);
    if (routing.cutover.dualWriteLegacy) {
      await mirrorGenerationSourceToLegacy(database, routing.writeRepo, 'pack');
    }
    return result;
  }

  await addCachedPretrainedEmbeddingsInBatches(normalized);
  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE], {
    journalMutation: { op: 'replacePack', packId, records: normalized },
  });
  const completed = transactionResult(transaction);
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  const versions = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const keysRequest = store.index('packId').getAllKeys(IDBKeyRange.only(packId));

  keysRequest.onsuccess = () => {
    const currentRequest = store.index('packId').getAll(IDBKeyRange.only(packId));
    currentRequest.onsuccess = () => {
      const currentById = new Map(currentRequest.result.map((record) => [record.id, record]));
      const nextById = new Map(normalized.map((record) => [record.id, record]));
      const recordIds = new Set([...currentById.keys(), ...nextById.keys()]);
      for (const key of keysRequest.result) store.delete(key);
      for (const id of recordIds) {
        const current = currentById.get(id) || null;
        const next = nextById.get(id) || null;
        const versionRequest = versions.index('sourceRecord').getAll(['pack', id]);
        versionRequest.onsuccess = () => {
          if (next) {
            queueVersionChange(versions, versionRequest.result, current, next, 'pack');
            store.put(next);
            return;
          }
          for (const version of versionRequest.result) {
            if (version.status === 'active') {
              versions.put({ ...version, status: 'superseded' });
            }
          }
        };
        versionRequest.onerror = () => abortTransactionSafely(transaction);
      }
    };
    currentRequest.onerror = () => abortTransactionSafely(transaction);
  };
  keysRequest.onerror = () => abortTransactionSafely(transaction);

  await completed;
  return { packId, written: normalized.length };
}

export async function removeKnowledgePack(packId, { bypassGenerationRouting = false } = {}) {
  if (typeof packId !== 'string' || !packId.trim()) return false;
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.removeKnowledgePack(packId);
    if (routing.cutover.dualWriteLegacy) {
      await mirrorGenerationSourceToLegacy(database, routing.writeRepo, 'pack');
    }
    return result;
  }

  const transaction = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE, KNOWLEDGE_VERSIONS_STORE], {
    journalMutation: { op: 'removePack', packId },
  });
  const completed = transactionResult(transaction);
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  const versions = transaction.objectStore(KNOWLEDGE_VERSIONS_STORE);
  const recordsRequest = store.index('packId').getAll(IDBKeyRange.only(packId));
  recordsRequest.onsuccess = () => {
    for (const record of recordsRequest.result) {
      store.delete(['pack', record.id]);
      const versionsRequest = versions.index('sourceRecord').getAll(['pack', record.id]);
      versionsRequest.onsuccess = () => {
        for (const version of versionsRequest.result) {
          if (version.status === 'active') {
            versions.put({ ...version, status: 'superseded' });
          }
        }
      };
      versionsRequest.onerror = () => abortTransactionSafely(transaction);
    }
  };
  recordsRequest.onerror = () => abortTransactionSafely(transaction);

  await completed;
  return true;
}

/**
 * @param {{ limitPerTerm?: number, maxCandidates?: number, maxIndexedTerms?: number, source?: 'bundled' | 'custom' | 'learned' | 'pack' | null, bypassGenerationRouting?: boolean }} options
 */
export async function searchKnowledgeCandidates(query, options = {}) {
  const {
    limitPerTerm = MAX_SEARCH_CANDIDATES_PER_TERM,
    maxCandidates = 1200,
    maxIndexedTerms = 6,
    source = null,
    bypassGenerationRouting = false,
  } = options;
  const normalizedQuery = normalizeText(query);
  if (!normalizedQuery) return [];
  if (source !== null && !['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }
  if (!Number.isInteger(limitPerTerm) || limitPerTerm < 1 || limitPerTerm > 5000 ||
    !Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 10000 ||
    !Number.isInteger(maxIndexedTerms) || maxIndexedTerms < 1 || maxIndexedTerms > 12) {
    throw new RangeError('Giới hạn tìm kiếm không hợp lệ.');
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    return routing.readRepo.searchKnowledgeCandidates(query, {
      limitPerTerm,
      maxCandidates,
      maxIndexedTerms,
      source,
    });
  }
  const queryTokens = uniqueStrings(
    normalizedQuery.split(' ').filter(Boolean),
    12
  );
  const readTransaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const readCompleted = transactionResult(readTransaction);
  const store = readTransaction.objectStore(KNOWLEDGE_STORE);
  const exactIndex = store.index('normalizedQuestionSource');
  const aliasIndex = store.index('normalizedAliases');
  const tokenIndex = store.index(source ? 'sourceTokenIds' : 'tokens');
  const sourcePriority = ['learned', 'custom', 'bundled', 'pack'];

  const exactSources = source ? [source] : sourcePriority;
  const exactRequests = exactSources.map((recordSource) =>
    requestResult(exactIndex.getAll(
      IDBKeyRange.only([normalizedQuery, recordSource]),
      limitPerTerm
    ))
  );
  if (!source) {
    exactRequests.push(
      requestResult(aliasIndex.getAll(IDBKeyRange.only(normalizedQuery), limitPerTerm))
    );
  }
  const rangeForToken = (token) => {
    if (!source) return IDBKeyRange.only(token);
    const prefix = `${source}|${token}|`;
    return IDBKeyRange.bound(prefix, `${prefix}\uffff`, false, false);
  };
  const tokenCountRequests = queryTokens.map((token) =>
    requestResult(tokenIndex.count(rangeForToken(token))).then((count) => ({ token, count }))
  );

  const [exactGroups, tokenCounts] = await Promise.all([
    Promise.all(exactRequests),
    Promise.all(tokenCountRequests),
  ]);
  await readCompleted;

  const rarestTokens = tokenCounts
    .filter(({ count }) => count > 0)
    .sort((left, right) => left.count - right.count || left.token.localeCompare(right.token))
    .slice(0, maxIndexedTerms);

  let tokenGroups = [];
  if (rarestTokens.length) {
    const tokenTransaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
    const tokenCompleted = transactionResult(tokenTransaction);
    const index = tokenTransaction.objectStore(KNOWLEDGE_STORE).index('tokens');
    const candidateIndex = source
      ? tokenTransaction.objectStore(KNOWLEDGE_STORE).index('sourceTokenIds')
      : index;
    tokenGroups = await Promise.all(rarestTokens.map(({ token }) =>
      requestResult(candidateIndex.getAll(rangeForToken(token), limitPerTerm))
    ));
    await tokenCompleted;
  }

  const byIdentity = new Map();
  const priority = { learned: 3, custom: 2, bundled: 1, pack: 0 };

  for (const record of [...exactGroups, ...tokenGroups].flat()) {
    if (!record || record.status !== 'approved' || (source && record.source !== source)) continue;
    const identity = `${record.id}::${record.normalizedQuestion}`;
    const existing = byIdentity.get(identity);
    if (!existing || priority[record.source] > priority[existing.source]) {
      byIdentity.set(identity, record);
    }
  }

  const rankedCandidates = [...byIdentity.values()].map((record) => {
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
  });

  return rankedCandidates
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


/**
 * @param {{ source?: 'bundled' | 'custom' | 'learned' | 'pack' | null, limit?: number, candidateLimit?: number, minScore?: number }} options
 */
export async function searchPretrainedKnowledgeVectors(query, {
  source = null,
  limit = 20,
  candidateLimit = 500,
  minScore = 0.05,
  bypassGenerationRouting = false,
} = {}) {
  try {
    const database = await openKnowledgeDatabase();
    const routing = await readGenerationRouting(database, { bypassGenerationRouting });
    if (routing.active) {
      return await routing.readRepo.searchPretrainedKnowledgeVectors(query, { source, limit, candidateLimit, minScore });
    }
    const metadata = await getPretrainedEmbeddingMetadata();
    if (!metadata?.ready) return null;
    const embedding = await import('../../engines/retrieval/pretrainedEmbedding.js');
    const [queryVector] = await embedding.embedTextsPretrained([query]);
    if (!queryVector) return null;
    const keys = embedding.pretrainedEmbeddingKeys(queryVector);
    if (!keys.length) return null;

    const countTransaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
    const countDone = transactionResult(countTransaction);
    const index = countTransaction.objectStore(KNOWLEDGE_STORE).index('pretrainedVectorKeys');
    const counts = await Promise.all(keys.map(async (key) => ({
      key,
      count: await requestResult(index.count(IDBKeyRange.only(key))),
    })));
    await countDone;

    const rarest = counts.filter((item) => item.count > 0)
      .sort((left, right) => left.count - right.count || left.key.localeCompare(right.key))
      .slice(0, 6);
    if (!rarest.length) return null;

    const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
    const completed = transactionResult(transaction);
    const vectorIndex = transaction.objectStore(KNOWLEDGE_STORE).index('pretrainedVectorKeys');
    const groups = await Promise.all(rarest.map(({ key }) =>
      requestResult(vectorIndex.getAll(IDBKeyRange.only(key), candidateLimit))
    ));
    await completed;

    const unique = new Map();
    for (const record of groups.flat()) {
      if (!record || record.status !== 'approved' || !record.pretrainedEmbedding ||
        (source && record.source !== source)) continue;
      unique.set(record.source + '\\u0000' + record.id, record);
    }
    return [...unique.values()]
      .map((record) => ({
        record,
        score: embedding.cosineQuantizedEmbedding(record.pretrainedEmbedding, queryVector),
      }))
      .filter((item) => item.score >= minScore)
      .sort((left, right) => right.score - left.score ||
        left.record.source.localeCompare(right.record.source) ||
        left.record.id.localeCompare(right.record.id))
      .slice(0, limit);
  } catch {
    return null;
  }
}

export async function searchKnowledgeVectors(query, {
  source = null,
  limit = 20,
  candidateLimit = 500,
  minScore = 0.05,
  bypassGenerationRouting = false,
} = {}) {
  if (typeof query !== 'string' || !query.trim()) return [];
  if (source !== null && !['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }
  if (!Number.isInteger(limit) || limit < 1 || limit > 200 ||
    !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
    typeof minScore !== 'number' || minScore < -1 || minScore > 1) {
    throw new RangeError('Tham số Vector Search không hợp lệ.');
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    return routing.readRepo.searchKnowledgeVectors(query, { source, limit, candidateLimit, minScore });
  }

  const pretrained = await searchPretrainedKnowledgeVectors(query, { source, limit, candidateLimit, minScore, bypassGenerationRouting: true });
  if (pretrained?.length) return pretrained;

  const queryVector = embedTextOffline(query);
  const vectorKeys = getOfflineVectorKeys(query, 12);
  if (!vectorKeys.length) return [];
  const countTransaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const countDone = transactionResult(countTransaction);
  const vectorIndex = countTransaction.objectStore(KNOWLEDGE_STORE).index('vectorKeys');
  const counts = await Promise.all(vectorKeys.map(async (key) => ({
    key,
    count: await requestResult(vectorIndex.count(IDBKeyRange.only(key))),
  })));
  await countDone;

  const rarestKeys = counts.filter((item) => item.count > 0)
    .sort((left, right) => left.count - right.count || left.key.localeCompare(right.key))
    .slice(0, 6);
  if (!rarestKeys.length) return [];

  const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const index = transaction.objectStore(KNOWLEDGE_STORE).index('vectorKeys');
  const groups = await Promise.all(rarestKeys.map(({ key }) =>
    requestResult(index.getAll(IDBKeyRange.only(key), candidateLimit))
  ));
  await completed;

  const unique = new Map();
  for (const record of groups.flat()) {
    if (!record || record.status !== 'approved' || (source && record.source !== source)) continue;
    unique.set(record.source + '\u0000' + record.id, record);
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

export async function rebuildPretrainedEmbeddingIndex({
  batchSize = 32,
  onProgress,
  bypassGenerationRouting = false,
} = {}) {
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 128) {
    throw new RangeError('Kích thước lô embedding phải từ 1 đến 128.');
  }
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.rebuildPretrainedEmbeddingIndex({ batchSize, onProgress });
    if (routing.cutover.dualWriteLegacy) {
      for (const source of ['bundled', 'custom', 'learned', 'pack']) {
        await mirrorGenerationSourceToLegacy(database, routing.writeRepo, source);
      }
    }
    return result;
  }

  const embedding = await import('../../engines/retrieval/pretrainedEmbedding.js');
  const total = await countKnowledgeRecords(null, { bypassGenerationRouting: true });
  let processed = 0;
  let skipped = 0;
  let afterKey = null;

  while (true) {
    const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
    const completed = transactionResult(transaction);
    const range = afterKey === null ? undefined : IDBKeyRange.lowerBound(afterKey, true);
    const records = await requestResult(
      transaction.objectStore(KNOWLEDGE_STORE).getAll(range, batchSize)
    );
    await completed;
    if (!records.length) break;

    const vectors = await embedding.embedTextsPretrained(records.map(getPretrainedEmbeddingInput));
    if (!vectors) throw new Error('Mô hình embedding chưa được cài đặt trong bộ nhớ cache của trình duyệt.');

    const write = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE], {
      journalMutation: { op: 'rebuildEmbedding', batchSize },
    });
    const writeDone = transactionResult(write);
    const store = write.objectStore(KNOWLEDGE_STORE);
    for (let index = 0; index < records.length; index += 1) {
      const snapshot = records[index];
      const embeddingFields = {
        pretrainedEmbedding: embedding.quantizePretrainedEmbedding(vectors[index]),
        pretrainedVectorKeys: embedding.pretrainedEmbeddingKeys(vectors[index]),
        pretrainedEmbeddingVersion: embedding.PRETRAINED_EMBEDDING_VERSION,
      };
      const currentRequest = store.get([snapshot.source, snapshot.id]);
      currentRequest.onsuccess = () => {
        const updated = mergePretrainedEmbeddingIntoCurrentRecord(
          currentRequest.result,
          snapshot,
          embeddingFields,
        );
        if (!updated) {
          skipped += 1;
          return;
        }
        store.put(updated);
        processed += 1;
      };
      currentRequest.onerror = () => abortTransactionSafely(write);
    }
    await writeDone;
    afterKey = [records[records.length - 1].source, records[records.length - 1].id];
    if (typeof onProgress === 'function') onProgress({ processed, total, skipped });
  }

  return { processed, total, skipped };
}

export async function clearPretrainedEmbeddingIndex({
  batchSize = KNOWLEDGE_BATCH_SIZE,
  onProgress,
  bypassGenerationRouting = false,
} = {}) {
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
    throw new RangeError('Kích thước lô xóa embedding phải từ 1 đến 1000.');
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    const result = await routing.writeRepo.clearPretrainedEmbeddingIndex({ batchSize, onProgress });
    pretrainedEmbeddingMetadataPromise = Promise.resolve(undefined);
    if (routing.cutover.dualWriteLegacy) {
      for (const source of ['bundled', 'custom', 'learned', 'pack']) {
        await mirrorGenerationSourceToLegacy(database, routing.writeRepo, source);
      }
    }
    return result;
  }

  const total = await countKnowledgeRecords(null, { bypassGenerationRouting: true });
  await setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });

  let processed = 0;
  let afterKey = null;
  while (true) {
    const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
    const completed = transactionResult(transaction);
    const range = afterKey === null ? undefined : IDBKeyRange.lowerBound(afterKey, true);
    const records = await requestResult(
      transaction.objectStore(KNOWLEDGE_STORE).getAll(range, batchSize)
    );
    await completed;
    if (!records.length) break;

    const write = createLegacyKnowledgeWriteTransaction(database, [KNOWLEDGE_STORE], {
      journalMutation: { op: 'clearEmbedding', batchSize },
    });
    const writeDone = transactionResult(write);
    const store = write.objectStore(KNOWLEDGE_STORE);
    for (const snapshot of records) {
      const currentRequest = store.get([snapshot.source, snapshot.id]);
      currentRequest.onsuccess = () => {
        const current = currentRequest.result;
        if (!current) return;
        delete current.pretrainedEmbedding;
        delete current.pretrainedVectorKeys;
        delete current.pretrainedEmbeddingVersion;
        store.put(current);
      };
      currentRequest.onerror = () => abortTransactionSafely(write);
    }
    await writeDone;

    processed += records.length;
    afterKey = [records[records.length - 1].source, records[records.length - 1].id];
    if (typeof onProgress === 'function') onProgress({ processed, total });
  }

  const metadataTransaction = database.transaction(KNOWLEDGE_METADATA_STORE, 'readwrite');
  const metadataDone = transactionResult(metadataTransaction);
  metadataTransaction.objectStore(KNOWLEDGE_METADATA_STORE).delete('pretrained-embedding-v1');
  await metadataDone;
  pretrainedEmbeddingMetadataPromise = Promise.resolve(undefined);
  return { processed, total };
}

export async function searchKnowledgeHybridCandidates(query, options = {}) {
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, {
    bypassGenerationRouting: Boolean(options?.bypassGenerationRouting),
  });
  if (routing.active) {
    return routing.readRepo.searchHybridCandidates(query, options);
  }

  const maxCandidates = options.maxCandidates || 1200;
  const vectorLimit = Math.min(maxCandidates, 200);
  const lexicalLimit = Math.max(1, maxCandidates - vectorLimit);
  const [lexical, vector] = await Promise.all([
    searchKnowledgeCandidates(query, { ...options, maxCandidates: lexicalLimit, bypassGenerationRouting: true }),
    searchKnowledgeVectors(query, {
      limit: vectorLimit,
      candidateLimit: Math.min(options.limitPerTerm || 500, 1000),
      bypassGenerationRouting: true,
    }),
  ]);
  const merged = new Map();
  for (const item of vector) merged.set(item.record.source + '\u0000' + item.record.id, item.record);
  for (const record of lexical) {
    const identity = record.source + '\u0000' + record.id;
    if (!merged.has(identity)) merged.set(identity, record);
  }
  return [...merged.values()].slice(0, maxCandidates);
}

export async function getKnowledgePage({
  source = 'learned',
  afterId = null,
  limit = 50,
  query = '',
  expectedGenerationId = null,
  expectedPointerRevision = null,
  bypassGenerationRouting = false,
} = {}) {
  if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }
  if (afterId !== null && (typeof afterId !== 'string' || !afterId.trim())) {
    throw new TypeError('Con trỏ phân trang không hợp lệ.');
  }
  if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
    throw new RangeError('Kích thước trang phải từ 1 đến 200.');
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, {
    bypassGenerationRouting,
    expectedGenerationId,
    expectedPointerRevision,
  });
  if (routing.active) {
    return routing.readRepo.getPage({ source, afterId, limit, query });
  }

  const normalizedQuery = normalizeText(query);
  const records = [];

  if (normalizedQuery) {
    const queryTokens = uniqueStrings(
      normalizedQuery.split(' ').filter(Boolean),
      12
    );
    if (!queryTokens.length) {
      return { records, nextCursor: null, hasMore: false, limit };
    }

    const indexTransaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
    const indexDone = transactionResult(indexTransaction);
    const postingIndex = indexTransaction.objectStore(KNOWLEDGE_STORE).index('sourceTokenIds');
    const prefixFor = (token) => source + '|' + token + '|';
    const counts = await Promise.all(queryTokens.map(async (token) => {
      const prefix = prefixFor(token);
      return {
        token,
        count: await requestResult(postingIndex.count(
          IDBKeyRange.bound(prefix, prefix + '\uffff', false, false)
        )),
      };
    }));
    await indexDone;

    const rarest = counts.filter((item) => item.count > 0)
      .sort((left, right) => left.count - right.count || left.token.localeCompare(right.token))[0];
    if (!rarest) return { records, nextCursor: null, hasMore: false, limit };

    const prefix = prefixFor(rarest.token);
    let scanAfterId = afterId;
    const candidateBatchSize = 256;

    while (records.length <= limit) {
      const lower = scanAfterId === null ? prefix : prefix + encodeURIComponent(scanAfterId);
      const range = IDBKeyRange.bound(lower, prefix + '\uffff', scanAfterId !== null, false);
      const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
      const completed = transactionResult(transaction);
      const candidates = await requestResult(
        transaction.objectStore(KNOWLEDGE_STORE).index('sourceTokenIds')
          .getAll(range, candidateBatchSize)
      );
      await completed;
      if (!candidates.length) {
        break;
      }

      scanAfterId = candidates[candidates.length - 1].id;
      for (const record of candidates) {
        if (record.source !== source || record.status !== 'approved') continue;
        const searchable = `${record.question} ${record.answer} ${(record.keywords || []).join(' ')} ${(record.aliases || []).join(' ')}`;
        const foldedSearchable = normalizeSearchText(searchable);
        const foldedQuery = normalizeSearchText(query);
        if (normalizeText(searchable).includes(normalizedQuery) ||
          foldedSearchable.includes(foldedQuery)) {
          records.push(record);
          if (records.length > limit) break;
        }
      }
    }
  } else {
    const range = IDBKeyRange.lowerBound(
      afterId === null ? [source, ''] : [source, afterId],
      afterId !== null
    );
    const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
    const completed = transactionResult(transaction);
    const request = transaction.objectStore(KNOWLEDGE_STORE).openCursor(range);
    const cursorTask = new Promise((resolve, reject) => {
      request.onerror = () => reject(request.error || new Error('Không thể đọc trang kiến thức.'));
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) { resolve(); return; }
        const record = cursor.value;
        if (record.source !== source) { resolve(); return; }
        if (record.status === 'approved') {
          records.push(record);
          if (records.length > limit) { resolve(); return; }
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
  }

  const hasMore = records.length > limit;
  const pageRecords = hasMore ? records.slice(0, limit) : records;
  return {
    records: pageRecords,
    nextCursor: hasMore ? pageRecords.at(-1)?.id ?? null : null,
    hasMore,
    limit,
  };
}

export async function listKnowledgeRecords({
  source = 'learned',
  offset = 0,
  limit = 50,
  query = '',
  bypassGenerationRouting = false,
} = {}) {
  if (!['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }
  if (!Number.isInteger(offset) || offset < 0 ||
    !Number.isInteger(limit) || limit < 1 || limit > 200) {
    throw new RangeError('Phân trang yêu cầu offset không âm và limit từ 1 đến 200.');
  }

  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    return routing.readRepo.listRecords({ source, offset, limit, query });
  }

  const normalizedQuery = normalizeText(query);
  if (normalizedQuery) {
    let afterId = null;
    let total = 0;
    const results = [];
    while (true) {
      const page = await getKnowledgePage({
        source,
        afterId,
        limit: 200,
        query: normalizedQuery,
        bypassGenerationRouting: true,
      });
      for (const record of page.records) {
        if (total >= offset && results.length < limit) results.push(record);
        total += 1;
      }
      if (!page.hasMore || !page.nextCursor) break;
      afterId = page.nextCursor;
    }
    return {
      records: results,
      total,
      offset,
      limit,
      hasMore: offset + results.length < total,
    };
  }

  const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const index = transaction.objectStore(KNOWLEDGE_STORE).index('source');
  const request = index.openCursor(IDBKeyRange.only(source));
  const records = [];
  let matched = 0;

  const cursorTask = new Promise((resolve, reject) => {
    request.onerror = () => reject(request.error || new Error('Không thể đọc trang kiến thức.'));
    request.onsuccess = () => {
      const cursor = request.result;
      if (!cursor) { resolve(); return; }
      const record = cursor.value;
      const searchable = normalizedQuery
        ? normalizeText(`${record.question} ${record.answer} ${(record.keywords || []).join(' ')}`).includes(normalizedQuery)
        : true;
      if (record.status === 'approved' && searchable) {
        if (matched >= offset && records.length < limit) records.push(record);
        matched += 1;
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

  return {
    records,
    offset,
    limit,
    total: matched,
    hasMore: offset + records.length < matched,
  };
}

export async function countKnowledgeRecords(source = null, { bypassGenerationRouting = false } = {}) {
  if (source !== null && !['bundled', 'custom', 'learned', 'pack'].includes(source)) {
    throw new Error(`Nguồn kiến thức không hợp lệ: ${source}.`);
  }
  const database = await openKnowledgeDatabase();
  const routing = await readGenerationRouting(database, { bypassGenerationRouting });
  if (routing.active) {
    return routing.readRepo.countKnowledgeRecords(source);
  }
  const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const completed = transactionResult(transaction);
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  const countRequest = source === null
    ? store.count()
    : store.index('source').count(IDBKeyRange.only(source));
  const count = await requestResult(countRequest);
  await completed;
  return count;
}

export async function getGenerationCutoverConfig(databaseArg = null) {
  const database = databaseArg || await openKnowledgeDatabase();
  if (!database.objectStoreNames.contains(KNOWLEDGE_METADATA_STORE)) {
    return { mode: 'legacy', activeGenerationId: null, dualWriteLegacy: false };
  }
  const tx = database.transaction(KNOWLEDGE_METADATA_STORE, 'readonly');
  const done = transactionResult(tx);
  const entry = await requestResult(tx.objectStore(KNOWLEDGE_METADATA_STORE).get(GENERATION_CUTOVER_KEY));
  await done;
  return entry?.value || { mode: 'legacy', activeGenerationId: null, dualWriteLegacy: false };
}

export async function setGenerationCutoverConfig(config) {
  const database = await openKnowledgeDatabase();
  const next = {
    mode: config?.mode === 'generation' ? 'generation' : 'legacy',
    activeGenerationId: config?.activeGenerationId || null,
    dualWriteLegacy: Boolean(config?.dualWriteLegacy),
    ...(config?.reason ? { reason: config.reason } : {}),
    updatedAt: new Date().toISOString(),
  };
  const tx = database.transaction(KNOWLEDGE_METADATA_STORE, 'readwrite');
  const done = transactionResult(tx);
  tx.objectStore(KNOWLEDGE_METADATA_STORE).put({
    key: GENERATION_CUTOVER_KEY,
    value: next,
    updatedAt: next.updatedAt,
  });
  await done;
  emitGenerationBroadcast({ type: 'generation-cutover-changed', ...next });
  return next;
}

export async function enableGenerationCutover({
  generationId = null,
  dualWriteLegacy = false,
  useDualWrite = true,
  verifyChecksum = true,
  onProgress,
} = {}) {
  const database = await openKnowledgeDatabase();
  const lifecycle = new GenerationLifecycleManager(database, { metadataStore: KNOWLEDGE_METADATA_STORE });

  // A pre-built generation can be stale by the time it is activated. Production
  // cutover therefore always starts from a fresh journaled migration and keeps
  // the legacy write fence through the pointer + routing switch.
  if (generationId) {
    throw new Error('Không kích hoạt generation dựng sẵn: hãy chạy migration dual-write mới để bảo toàn mọi ghi đã xác nhận.');
  }
  if (!useDualWrite) {
    throw new Error('Production cutover yêu cầu migration dual-write có journal; snapshot-only không bảo đảm không mất ghi.');
  }

  const targetId = `gen-cutover-${Date.now().toString(36)}-${globalThis.crypto?.randomUUID?.()?.slice(0, 8) || 'init'}`;
  const migration = await lifecycle.migrateLegacyWithDualWrite({
    generationId: targetId,
    activate: true,
    activateCutover: true,
    dualWriteLegacy,
    onProgress,
  });
  const health = await lifecycle.verifyGenerationIntegrity(targetId, { verifyChecksum });
  if (!health.ok) {
    // Do not route reads back to legacy after activation: with dual-write disabled,
    // accepted generation writes may not exist in legacy. Keep generation routing
    // active until an explicit fenced recovery can reconcile both stores.
    throw new Error(
      `Generation "${targetId}" không đạt kiểm tra toàn vẹn: ${health.reason}. ` +
      'Generation routing remains active to prevent user writes from disappearing.'
    );
  }

  return {
    cutover: await getGenerationCutoverConfig(database),
    pointer: await lifecycle.getPointer(),
    health,
    migration,
  };
}

export async function disableGenerationCutover({ reason = 'manual-rollback' } = {}) {
  return setGenerationCutoverConfig({
    mode: 'legacy',
    activeGenerationId: null,
    dualWriteLegacy: false,
    reason,
  });
}

export async function rollbackActiveGeneration(targetGenerationId = null) {
  const database = await openKnowledgeDatabase();
  const lifecycle = new GenerationLifecycleManager(database, { metadataStore: KNOWLEDGE_METADATA_STORE });
  const manifests = await lifecycle.listGenerations();
  const target = targetGenerationId
    ? manifests.find((m) => m.generationId === targetGenerationId)
    : manifests
        .filter((m) => m.state === 'retained')
        .sort((a, b) =>
          String(b.retainedAt || b.activatedAt || b.createdAt || '').localeCompare(
            String(a.retainedAt || a.activatedAt || a.createdAt || '')
          )
        )[0];

  if (!target || target.state !== 'retained') {
    throw new Error('Không có generation dự phòng ở trạng thái retained để rollback.');
  }
  const health = await lifecycle.verifyGenerationIntegrity(target.generationId, { verifyChecksum: true });
  if (!health.ok) {
    throw new Error(`Generation rollback "${target.generationId}" không hợp lệ: ${health.reason}.`);
  }
  const pointer = await lifecycle.rollbackGeneration(target.generationId);
  const currentCutover = await getGenerationCutoverConfig(database);
  const cutover = await setGenerationCutoverConfig({
    mode: 'generation',
    activeGenerationId: target.generationId,
    dualWriteLegacy: Boolean(currentCutover?.dualWriteLegacy),
    reason: 'generation-rollback',
  });
  return { activeGenerationId: target.generationId, pointer, cutover, health };
}

export async function getGenerationCutoverStatus({ verifyChecksum = false } = {}) {
  const database = await openKnowledgeDatabase();
  const lifecycle = new GenerationLifecycleManager(database, { metadataStore: KNOWLEDGE_METADATA_STORE });
  const [cutover, pointer, manifests] = await Promise.all([
    getGenerationCutoverConfig(database),
    lifecycle.getPointer(),
    lifecycle.listGenerations(),
  ]);
  const activeHealth = pointer?.generationId
    ? await lifecycle.verifyGenerationIntegrity(pointer.generationId, { verifyChecksum })
    : null;
  return { cutover, pointer, manifests, activeHealth };
}

function canonicalParityValue(value) {
  if (Array.isArray(value)) return value.map(canonicalParityValue);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.keys(value)
    .filter((key) => key !== 'generationId')
    .sort()
    .map((key) => [key, canonicalParityValue(value[key])]));
}

export async function verifyShadowParity({ sampleQuery = '', pageSize = 200, maxDiffs = 50 } = {}) {
  if (!Number.isInteger(pageSize) || pageSize < 1 || pageSize > 1000 ||
    !Number.isInteger(maxDiffs) || maxDiffs < 1 || maxDiffs > 500) {
    throw new RangeError('Shadow parity pageSize/maxDiffs is invalid.');
  }
  const database = await openKnowledgeDatabase();
  const lifecycle = new GenerationLifecycleManager(database, { metadataStore: KNOWLEDGE_METADATA_STORE });
  const pointer = await lifecycle.getPointer();
  if (!pointer?.generationId) {
    return { inSync: false, diffs: ['missing_active_generation'], legacyCounts: {}, generationCounts: {} };
  }
  const sources = ['bundled', 'custom', 'learned', 'pack'];
  const repo = new GenerationKnowledgeRepository(database, pointer.generationId, {
    metadataStore: KNOWLEDGE_METADATA_STORE,
    expectedPointerRevision: pointer.revision,
  });

  const [legacyTotal, genTotal, ...sourcePairs] = await Promise.all([
    countKnowledgeRecords(null, { bypassGenerationRouting: true }),
    repo.countKnowledgeRecords(null),
    ...sources.map(async (source) => [
      source,
      await countKnowledgeRecords(source, { bypassGenerationRouting: true }),
      await repo.countKnowledgeRecords(source),
    ]),
  ]);

  const diffs = [];
  const addDiff = (value) => {
    if (diffs.length < maxDiffs) diffs.push(value);
  };
  const legacyCounts = { total: legacyTotal };
  const generationCounts = { total: genTotal };
  if (legacyTotal !== genTotal) addDiff(`total: legacy=${legacyTotal} vs generation=${genTotal}`);

  for (const [source, legacyCount, genCount] of sourcePairs) {
    legacyCounts[source] = legacyCount;
    generationCounts[source] = genCount;
    if (legacyCount !== genCount) addDiff(`${source}: legacy=${legacyCount} vs generation=${genCount}`);

    let afterLegacyId = null;
    let afterGenerationId = null;
    while (diffs.length < maxDiffs) {
      const [legacyPage, generationPage] = await Promise.all([
        getKnowledgePage({
          source, afterId: afterLegacyId, limit: pageSize, approvedOnly: false,
          bypassGenerationRouting: true,
        }),
        repo.getPage({
          source, afterId: afterGenerationId, limit: pageSize, approvedOnly: false,
        }),
      ]);
      const legacyRows = legacyPage.records.map(canonicalParityValue);
      const generationRows = generationPage.records.map(canonicalParityValue);
      if (JSON.stringify(legacyRows) !== JSON.stringify(generationRows)) {
        const legacyById = new Map(legacyPage.records.map((record) => [record.id, record]));
        const generationById = new Map(generationPage.records.map((record) => [record.id, record]));
        const ids = [...new Set([...legacyById.keys(), ...generationById.keys()])].sort();
        const mismatch = ids.find((id) =>
          JSON.stringify(canonicalParityValue(legacyById.get(id) ?? null)) !==
          JSON.stringify(canonicalParityValue(generationById.get(id) ?? null))
        );
        addDiff(`${source} record parity mismatch: ${mismatch || 'page ordering/content'}`);
        break;
      }
      if (!legacyPage.hasMore && !generationPage.hasMore) break;
      if (!legacyPage.nextCursor || !generationPage.nextCursor) {
        addDiff(`${source} record pagination mismatch`);
        break;
      }
      afterLegacyId = legacyPage.nextCursor;
      afterGenerationId = generationPage.nextCursor;
    }
  }

  let legacyVersionCursor = null;
  let generationVersionCursor = null;
  while (diffs.length < maxDiffs) {
    const [legacyPage, generationPage] = await Promise.all([
      getKnowledgeVersionPage({
        afterKey: legacyVersionCursor, limit: pageSize, bypassGenerationRouting: true,
      }),
      repo.getVersionPage({ afterKey: generationVersionCursor, limit: pageSize }),
    ]);
    if (JSON.stringify(legacyPage.records.map(canonicalParityValue)) !==
      JSON.stringify(generationPage.records.map(canonicalParityValue))) {
      addDiff('version history parity mismatch');
      break;
    }
    if (!legacyPage.hasMore && !generationPage.hasMore) break;
    if (!legacyPage.nextCursor || !generationPage.nextCursor) {
      addDiff('version history pagination mismatch');
      break;
    }
    legacyVersionCursor = legacyPage.nextCursor;
    generationVersionCursor = generationPage.nextCursor;
  }

  let legacyReviewCursor = null;
  let generationReviewCursor = null;
  while (diffs.length < maxDiffs) {
    const [legacyPage, generationPage] = await Promise.all([
      getKnowledgeReviewPage({
        afterId: legacyReviewCursor, limit: pageSize, bypassGenerationRouting: true,
      }),
      repo.getReviewPage({ afterId: generationReviewCursor, limit: pageSize }),
    ]);
    if (JSON.stringify(legacyPage.records.map(canonicalParityValue)) !==
      JSON.stringify(generationPage.records.map(canonicalParityValue))) {
      addDiff('review proposal parity mismatch');
      break;
    }
    if (!legacyPage.hasMore && !generationPage.hasMore) break;
    if (!legacyPage.nextCursor || !generationPage.nextCursor) {
      addDiff('review proposal pagination mismatch');
      break;
    }
    legacyReviewCursor = legacyPage.nextCursor;
    generationReviewCursor = generationPage.nextCursor;
  }

  if (sampleQuery && diffs.length < maxDiffs) {
    const [legacyMatches, genMatches] = await Promise.all([
      searchKnowledgeCandidates(sampleQuery, { bypassGenerationRouting: true }),
      repo.searchKnowledgeCandidates(sampleQuery),
    ]);
    const legacyIds = legacyMatches.map((record) => `${record.source}:${record.id}`);
    const genIds = genMatches.map((record) => `${record.source}:${record.id}`);
    if (JSON.stringify(legacyIds) !== JSON.stringify(genIds)) {
      addDiff(`search("${sampleQuery}"): legacy=[${legacyIds.join(',')}] vs generation=[${genIds.join(',')}]`);
    }
  }

  if (sampleQuery && diffs.length < maxDiffs) {
    const [legacyHybrid, generationHybrid] = await Promise.all([
      searchKnowledgeHybridCandidates(sampleQuery, { bypassGenerationRouting: true, maxCandidates: 200 }),
      repo.searchHybridCandidates(sampleQuery, { maxCandidates: 200 }),
    ]);
    const legacyHybridIds = legacyHybrid.map((record) => `${record.source}:${record.id}`);
    const generationHybridIds = generationHybrid.map((record) => `${record.source}:${record.id}`);
    if (JSON.stringify(legacyHybridIds) !== JSON.stringify(generationHybridIds)) {
      addDiff(`hybrid search("${sampleQuery}") ranking mismatch: legacy=[${legacyHybridIds.join(',')}] vs generation=[${generationHybridIds.join(',')}]`);
    }
  }

  return {
    inSync: diffs.length === 0,
    diffs,
    legacyCounts,
    generationCounts,
    generationId: pointer.generationId,
    pointerRevision: pointer.revision,
    compared: { records: legacyTotal, versionHistory: true, reviewProposals: true },
  };
}

export async function deleteKnowledgeDatabase() {
  closeGenerationBroadcastListener();
  if (databasePromise) {
    try {
      (await databasePromise).close();
    } catch {
      // The database may not have been opened successfully.
    }
    databasePromise = undefined;
  }
  pretrainedEmbeddingMetadataPromise = undefined;
  ensureIndexedDb();
  await new Promise((resolve, reject) => {
    const request = indexedDB.deleteDatabase(KNOWLEDGE_DB_NAME);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error || new Error('Không thể xóa cơ sở dữ liệu kiểm thử.'));
    request.onblocked = () => reject(new Error('Xóa cơ sở dữ liệu bị chặn bởi tab đang mở.'));
  });
}
