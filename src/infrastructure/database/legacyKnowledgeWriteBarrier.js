export const LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY = 'knowledge:legacy-write-barrier-v1';
const DEFAULT_BARRIER_LEASE_MS = 10 * 60 * 1000;
export const LEGACY_KNOWLEDGE_WRITE_REVISION_KEY = 'knowledge:legacy-write-revision-v1';
export const LEGACY_KNOWLEDGE_DUAL_WRITE_KEY = 'knowledge:generation-dual-write-v1';
export const GENERATION_CUTOVER_KEY = 'knowledge:generation-cutover-v1';
export const GENERATION_JOURNAL_PREFIX = 'knowledge:generation-journal:';
export const GENERATION_MIGRATION_PREFIX = 'knowledge:generation-migration:';
export const GENERATION_CLEANUP_PREFIX = 'knowledge:generation-cleanup:';

const RESERVED_EXACT_METADATA_KEYS = new Set([
  LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY,
  LEGACY_KNOWLEDGE_WRITE_REVISION_KEY,
  LEGACY_KNOWLEDGE_DUAL_WRITE_KEY,
  GENERATION_CUTOVER_KEY,
  'knowledge:active-generation',
]);

const RESERVED_PREFIX_METADATA_KEYS = [
  GENERATION_MIGRATION_PREFIX,
  GENERATION_JOURNAL_PREFIX,
  GENERATION_CLEANUP_PREFIX,
  'knowledge:generation-cutover:',
  'knowledge:generation-dual-write:',
  'restore:',
];

export function isReservedKnowledgeMetadataKey(key) {
  if (typeof key !== 'string') return false;
  if (RESERVED_EXACT_METADATA_KEYS.has(key)) return true;
  return RESERVED_PREFIX_METADATA_KEYS.some((prefix) => key.startsWith(prefix));
}

export function formatGenerationJournalKey(revision) {
  const numeric = Number(revision);
  if (!Number.isSafeInteger(numeric) || numeric < 1) {
    throw new RangeError('Journal revision must be a positive safe integer.');
  }
  return `${GENERATION_JOURNAL_PREFIX}${String(numeric).padStart(12, '0')}`;
}

export async function checkStorageQuotaForBytes(requiredBytes = 0, { safetyFactor = 1.1 } = {}) {
  const estimate = await globalThis.navigator?.storage?.estimate?.().catch(() => null);
  if (!estimate || !Number.isFinite(estimate.quota) || !Number.isFinite(estimate.usage)) {
    return { supported: false, quota: null, usage: null, available: null };
  }
  const available = Math.max(0, estimate.quota - estimate.usage);
  const needed = Math.ceil(Math.max(0, requiredBytes) * safetyFactor);
  if (needed > 0 && available < needed) {
    const error = new DOMException(
      `Không đủ dung lượng trình duyệt để sao lưu/migration (${available} bytes khả dụng, cần ${needed} bytes).`,
      'QuotaExceededError',
    );
    Object.assign(error, { requiredBytes: needed, availableBytes: available });
    throw error;
  }
  return { supported: true, quota: estimate.quota, usage: estimate.usage, available };
}

export function idbRequestResult(request, errorMessage = 'IndexedDB request failed.') {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error(errorMessage));
  });
}

export function idbTransactionResult(
  transaction,
  errorField = '__legacyWriteBarrierError',
  abortMessage = 'IndexedDB transaction aborted.',
  failMessage = 'IndexedDB transaction failed.',
) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction[errorField] || transaction.error || new Error(abortMessage));
    transaction.onerror = () => reject(transaction[errorField] || transaction.error || new Error(failMessage));
  });
}

export function abortIdbTransactionSafely(transaction) {
  try {
    transaction.abort();
  } catch (error) {
    if (!(error instanceof DOMException) && error?.name !== 'InvalidStateError') {
      throw error;
    }
    if (error?.name !== 'InvalidStateError') throw error;
  }
}

export function createUniqueId(prefix = '') {
  const random = globalThis.crypto?.randomUUID?.() ||
    `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  return prefix ? `${prefix}-${random}` : random;
}

export async function sha256Hex(input, unsupportedMessage = 'Trình duyệt không hỗ trợ Web Crypto API để xác minh checksum SHA-256.') {
  if (!globalThis.crypto?.subtle) {
    throw new Error(unsupportedMessage);
  }
  const data = typeof input === 'string' ? new TextEncoder().encode(input) : input;
  const digest = await globalThis.crypto.subtle.digest('SHA-256', data);
  return [...new Uint8Array(digest)]
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

function transactionPromise(transaction) {
  return idbTransactionResult(transaction);
}
function abortWithBarrierError(transaction, message) {
  transaction.__legacyWriteBarrierError = new Error(message);
  abortIdbTransactionSafely(transaction);
}
function makeOwnerId() {
  return createUniqueId('legacy-writer');
}

/**
 * Opens an IndexedDB readwrite transaction guarded by the durable legacy write
 * barrier, advances the monotonic legacy write revision, and atomically records
 * a replayable journal mutation when a dual-write migration is active.
 *
 * @param {IDBDatabase} database
 * @param {string[]} storeNames
 * @param {{ journalMutation?: Record<string, unknown> | null }} [options]
 */
export function createLegacyKnowledgeWriteTransaction(database, storeNames, { journalMutation = null } = {}) {
  const transaction = database.transaction([...new Set([...storeNames, 'metadata'])], 'readwrite');
  const metadataStore = transaction.objectStore('metadata');
  const request = metadataStore.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => abortWithBarrierError(transaction, 'Could not verify the legacy knowledge write barrier.');
  request.onsuccess = () => {
    const barrier = request.result?.value;
    if (barrier && (!Number.isFinite(barrier.expiresAt) || barrier.expiresAt > Date.now())) {
      abortWithBarrierError(transaction, 'Legacy knowledge writes are paused for a generation migration.');
      return;
    }
    const revisionRequest = metadataStore.get(LEGACY_KNOWLEDGE_WRITE_REVISION_KEY);
    revisionRequest.onerror = () => abortWithBarrierError(transaction, 'Could not advance the legacy knowledge revision.');
    revisionRequest.onsuccess = () => {
      const previous = revisionRequest.result?.value;
      const revision = Number.isSafeInteger(previous) && previous >= 0 ? previous + 1 : 1;
      const updatedAt = new Date().toISOString();
      metadataStore.put({
        key: LEGACY_KNOWLEDGE_WRITE_REVISION_KEY,
        value: revision,
        updatedAt,
      });
      const dualWriteRequest = metadataStore.get(LEGACY_KNOWLEDGE_DUAL_WRITE_KEY);
      dualWriteRequest.onerror = () => abortWithBarrierError(transaction, 'Could not inspect active dual-write migration state.');
      dualWriteRequest.onsuccess = () => {
        const dualWrite = dualWriteRequest.result?.value;
        if (dualWrite?.active && typeof dualWrite.generationId === 'string' && dualWrite.generationId) {
          const entry = transaction.__knowledgeJournalMutation || journalMutation || {
            op: 'untracked_legacy_tx',
            storeNames: [...storeNames],
          };
          metadataStore.put({
            key: formatGenerationJournalKey(revision),
            value: {
              revision,
              generationId: dualWrite.generationId,
              ...entry,
              recordedAt: updatedAt,
            },
            updatedAt,
          });
        }
      };
    };
  };
  return transaction;
}
export async function acquireLegacyKnowledgeWriteBarrier(database, { leaseMs = DEFAULT_BARRIER_LEASE_MS } = {}) {
  if (!Number.isInteger(leaseMs) || leaseMs < 30_000 || leaseMs > 60 * 60 * 1000) throw new RangeError('leaseMs must be between 30 seconds and one hour.');
  const ownerId = makeOwnerId();
  const transaction = database.transaction('metadata', 'readwrite');
  const done = transactionPromise(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => abortWithBarrierError(transaction, 'Could not read the legacy write barrier.');
  request.onsuccess = () => {
    const current = request.result?.value;
    if (current && (!Number.isFinite(current.expiresAt) || current.expiresAt > Date.now())) {
      abortWithBarrierError(transaction, 'Another legacy knowledge migration already holds the write barrier.');
      return;
    }
    const acquiredAt = Date.now();
    store.put({ key: LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, value: { ownerId, acquiredAt, renewedAt: acquiredAt, expiresAt: acquiredAt + leaseMs }, updatedAt: new Date(acquiredAt).toISOString() });
  };
  await done;
  return { ownerId, leaseMs };
}
export async function renewLegacyKnowledgeWriteBarrier(database, token) {
  if (!token?.ownerId || !Number.isInteger(token.leaseMs)) throw new TypeError('A valid legacy write barrier token is required.');
  const transaction = database.transaction('metadata', 'readwrite');
  const done = transactionPromise(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => abortWithBarrierError(transaction, 'Could not renew the legacy write barrier.');
  request.onsuccess = () => {
    const current = request.result?.value;
    if (!current || current.ownerId !== token.ownerId || current.expiresAt <= Date.now()) {
      abortWithBarrierError(transaction, 'Legacy knowledge write barrier ownership was lost.');
      return;
    }
    const renewedAt = Date.now();
    store.put({ key: LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY, value: { ...current, renewedAt, expiresAt: renewedAt + token.leaseMs }, updatedAt: new Date(renewedAt).toISOString() });
  };
  await done;
  return true;
}
export async function releaseLegacyKnowledgeWriteBarrier(database, token) {
  if (!token?.ownerId) return false;
  const transaction = database.transaction('metadata', 'readwrite');
  const done = transactionPromise(transaction);
  const store = transaction.objectStore('metadata');
  const request = store.get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => transaction.abort();
  request.onsuccess = () => { if (request.result?.value?.ownerId === token.ownerId) store.delete(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY); };
  await done;
  return true;
}

/** Read the monotonic mutation epoch while a caller holds the write barrier. */
export async function getLegacyKnowledgeWriteRevision(database) {
  const transaction = database.transaction('metadata', 'readonly');
  const done = transactionPromise(transaction);
  const request = transaction.objectStore('metadata').get(LEGACY_KNOWLEDGE_WRITE_REVISION_KEY);
  request.onerror = () => transaction.abort();
  const record = await new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('Could not read the legacy knowledge revision.'));
  });
  await done;
  const revision = record?.value;
  return Number.isSafeInteger(revision) && revision >= 0 ? revision : 0;
}

