export const LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY = 'knowledge:legacy-write-barrier-v1';
const DEFAULT_BARRIER_LEASE_MS = 10 * 60 * 1000;
export const LEGACY_KNOWLEDGE_WRITE_REVISION_KEY = 'knowledge:legacy-write-revision-v1';
function transactionPromise(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.__legacyWriteBarrierError || transaction.error || new Error('IndexedDB transaction aborted.'));
    transaction.onerror = () => reject(transaction.__legacyWriteBarrierError || transaction.error || new Error('IndexedDB transaction failed.'));
  });
}
function abortWithBarrierError(transaction, message) {
  transaction.__legacyWriteBarrierError = new Error(message);
  try { transaction.abort(); } catch (error) {
    if (!(error instanceof DOMException) || error.name !== 'InvalidStateError') throw error;
  }
}
function makeOwnerId() {
  return globalThis.crypto?.randomUUID?.() || 'legacy-writer-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
}
export function createLegacyKnowledgeWriteTransaction(database, storeNames) {
  const transaction = database.transaction([...new Set([...storeNames, 'metadata'])], 'readwrite');
  const request = transaction.objectStore('metadata').get(LEGACY_KNOWLEDGE_WRITE_BARRIER_KEY);
  request.onerror = () => abortWithBarrierError(transaction, 'Could not verify the legacy knowledge write barrier.');
  request.onsuccess = () => {
    const barrier = request.result?.value;
    if (barrier && (!Number.isFinite(barrier.expiresAt) || barrier.expiresAt > Date.now())) {
      abortWithBarrierError(transaction, 'Legacy knowledge writes are paused for a generation migration.');
      return;
    }
    const revisionRequest = transaction.objectStore('metadata')
      .get(LEGACY_KNOWLEDGE_WRITE_REVISION_KEY);
    revisionRequest.onerror = () => abortWithBarrierError(transaction, 'Could not advance the legacy knowledge revision.');
    revisionRequest.onsuccess = () => {
      const previous = revisionRequest.result?.value;
      const revision = Number.isSafeInteger(previous) && previous >= 0 ? previous + 1 : 1;
      transaction.objectStore('metadata').put({
        key: LEGACY_KNOWLEDGE_WRITE_REVISION_KEY,
        value: revision,
        updatedAt: new Date().toISOString(),
      });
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
