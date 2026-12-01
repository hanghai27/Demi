import {
  KNOWLEDGE_DB_NAME,
  KNOWLEDGE_METADATA_STORE,
  KNOWLEDGE_RESTORE_STAGING_STORE,
  KNOWLEDGE_STORE,
  openKnowledgeDatabase,
  normalizeKnowledgeRecord,
  getKnowledgePage,
} from './knowledgeDatabase.js';

export const KNOWLEDGE_BACKUP_FORMAT = 'demi-knowledge-stream';
export const KNOWLEDGE_BACKUP_VERSION = 1;
export const KNOWLEDGE_BACKUP_CHUNK_SIZE = 250;
const SOURCES = ['bundled', 'custom', 'learned', 'pack'];

function requireCrypto() {
  if (!globalThis.crypto?.subtle) {
    throw new Error('Trình duyệt cần Web Crypto API để kiểm tra checksum backup.');
  }
  return globalThis.crypto.subtle;
}

async function sha256(value) {
  const bytes = new TextEncoder().encode(value);
  const digest = await requireCrypto().digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

function line(value) {
  return new TextEncoder().encode(`${JSON.stringify(value)}\n`);
}

async function* backupLines({ chunkSize = KNOWLEDGE_BACKUP_CHUNK_SIZE } = {}) {
  if (!Number.isInteger(chunkSize) || chunkSize < 1 || chunkSize > 1000) {
    throw new RangeError('chunkSize phải nằm trong khoảng 1–1.000.');
  }
  yield line({
    type: 'header',
    format: KNOWLEDGE_BACKUP_FORMAT,
    version: KNOWLEDGE_BACKUP_VERSION,
    createdAt: new Date().toISOString(),
    chunkSize,
    sources: SOURCES,
  });

  let chunkIndex = 0;
  let totalRecords = 0;
  let chain = '0'.repeat(64);
  let batch = [];

  const emitChunk = async function* (records) {
    const payload = JSON.stringify(records);
    const checksum = await sha256(payload);
    chain = await sha256(`${chain}:${chunkIndex}:${checksum}`);
    yield line({ type: 'chunk', index: chunkIndex, count: records.length, checksum, chain, records });
    chunkIndex += 1;
    totalRecords += records.length;
  };

  for (const source of SOURCES) {
    let afterId = null;
    while (true) {
      const page = await getKnowledgePage({ source, afterId, limit: 200 });
      for (const record of page.records) {
        batch.push(record);
        if (batch.length >= chunkSize) {
          yield* emitChunk(batch);
          batch = [];
        }
      }
      if (!page.hasMore) break;
      afterId = page.nextCursor;
    }
  }
  if (batch.length) yield* emitChunk(batch);
  yield line({ type: 'end', chunks: chunkIndex, records: totalRecords, rootChecksum: chain });
}

export function createKnowledgeBackupStream(options) {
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

function makeRestoreId() {
  return `restore-${Date.now().toString(36)}-${globalThis.crypto.randomUUID()}`;
}

function transactionDone(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error || new Error('Giao dịch IndexedDB bị hủy.'));
    transaction.onerror = () => reject(transaction.error || new Error('Giao dịch IndexedDB thất bại.'));
  });
}

async function putStagedBatch(database, restoreId, startIndex, records) {
  const transaction = database.transaction(KNOWLEDGE_RESTORE_STAGING_STORE, 'readwrite');
  const done = transactionDone(transaction);
  const store = transaction.objectStore(KNOWLEDGE_RESTORE_STAGING_STORE);
  records.forEach((record, index) => store.put({
    key: [restoreId, startIndex + index],
    restoreId,
    index: startIndex + index,
    record,
  }));
  await done;
}

async function* readLines(file) {
  if (file?.stream && typeof file.stream === 'function') {
    const reader = file.stream().getReader();
    const decoder = new TextDecoder();
    let pending = '';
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
        if (done) break;
      }
      if (pending.trim()) yield pending;
    } finally {
      reader.releaseLock();
    }
    return;
  }
  if (typeof file?.text === 'function') {
    // Compatibility fallback for environments without File.stream().
    const text = await file.text();
    for (const entry of text.split(/\r?\n/)) if (entry.trim()) yield entry;
    return;
  }
  throw new TypeError('Tệp backup không hỗ trợ đọc dạng stream.');
}

export async function stageKnowledgeRestore(file, { batchSize = 250 } = {}) {
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
    throw new RangeError('batchSize phải nằm trong khoảng 1–1.000.');
  }
  const database = await openKnowledgeDatabase();
  const restoreId = makeRestoreId();
  let header = null;
  let end = null;
  let chunkIndex = 0;
  let totalRecords = 0;
  let chain = '0'.repeat(64);
  let staged = [];
  const identities = new Set();

  const receivingTransaction = database.transaction(KNOWLEDGE_METADATA_STORE, 'readwrite');
  const receivingDone = transactionDone(receivingTransaction);
  receivingTransaction.objectStore(KNOWLEDGE_METADATA_STORE).put({
    key: `restore:${restoreId}`,
    value: { restoreId, state: 'receiving', startedAt: new Date().toISOString() },
    updatedAt: new Date().toISOString(),
  });
  await receivingDone;

  try {
    for await (const rawLine of readLines(file)) {
      let item;
      try { item = JSON.parse(rawLine); }
      catch { throw new Error('Backup chứa dòng JSON không hợp lệ.'); }

      if (!header) {
        if (item.type !== 'header' || item.format !== KNOWLEDGE_BACKUP_FORMAT ||
          item.version !== KNOWLEDGE_BACKUP_VERSION ||
          !Array.isArray(item.sources) ||
          SOURCES.some((source) => !item.sources.includes(source))) {
          throw new Error('Định dạng hoặc phiên bản backup không được hỗ trợ.');
        }
        header = item;
        continue;
      }

      if (item.type === 'chunk') {
        if (end || item.index !== chunkIndex || !Array.isArray(item.records) ||
          item.count !== item.records.length || item.records.length < 1 ||
          item.records.length > 1000) {
          throw new Error('Cấu trúc chunk backup không hợp lệ.');
        }
        const payload = JSON.stringify(item.records);
        const checksum = await sha256(payload);
        if (checksum !== item.checksum) throw new Error(`Checksum chunk ${chunkIndex} không khớp.`);
        chain = await sha256(`${chain}:${chunkIndex}:${checksum}`);
        if (chain !== item.chain) throw new Error(`Chuỗi checksum chunk ${chunkIndex} không khớp.`);

        for (const rawRecord of item.records) {
          const source = rawRecord?.source;
          if (!SOURCES.includes(source)) throw new Error('Backup chứa nguồn kiến thức không hợp lệ.');
          const record = normalizeKnowledgeRecord(rawRecord, source);
          const identity = `${source}\u0000${record.id}`;
          if (identities.has(identity)) throw new Error(`Bản ghi trùng trong backup: ${source}/${record.id}.`);
          identities.add(identity);
          staged.push(record);
          if (staged.length >= batchSize) {
            await putStagedBatch(database, restoreId, totalRecords, staged);
            totalRecords += staged.length;
            staged = [];
          }
        }
        chunkIndex += 1;
        continue;
      }

      if (item.type === 'end') {
        if (end) throw new Error('Backup chứa nhiều manifest kết thúc.');
        end = item;
        continue;
      }
      throw new Error('Backup chứa loại dòng không được hỗ trợ.');
    }

    if (!header || !end || end.chunks !== chunkIndex || end.records !== totalRecords + staged.length ||
      end.rootChecksum !== chain) {
      throw new Error('Manifest cuối backup không khớp; dữ liệu có thể bị thiếu hoặc bị sửa đổi.');
    }
    if (staged.length) {
      await putStagedBatch(database, restoreId, totalRecords, staged);
      totalRecords += staged.length;
      staged = [];
    }

    const transaction = database.transaction(KNOWLEDGE_METADATA_STORE, 'readwrite');
    const done = transactionDone(transaction);
    transaction.objectStore(KNOWLEDGE_METADATA_STORE).put({
      key: `restore:${restoreId}`,
      value: { restoreId, state: 'staged', records: totalRecords, chunks: chunkIndex, rootChecksum: chain },
      updatedAt: new Date().toISOString(),
    });
    await done;
    return { restoreId, records: totalRecords, chunks: chunkIndex, rootChecksum: chain, state: 'staged' };
  } catch (error) {
    await discardStagedKnowledgeRestore(restoreId).catch(() => {});
    throw error;
  }
}

export async function discardStagedKnowledgeRestore(restoreId) {
  if (typeof restoreId !== 'string' || !restoreId.startsWith('restore-')) return false;
  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(
    [KNOWLEDGE_RESTORE_STAGING_STORE, KNOWLEDGE_METADATA_STORE],
    'readwrite'
  );
  const done = transactionDone(transaction);
  const staging = transaction.objectStore(KNOWLEDGE_RESTORE_STAGING_STORE);
  const request = staging.index('restoreId').openCursor(IDBKeyRange.only(restoreId));
  request.onsuccess = () => {
    const cursor = request.result;
    if (!cursor) return;
    if (cursor.value.restoreId === restoreId) cursor.delete();
    cursor.continue();
  };
  transaction.objectStore(KNOWLEDGE_METADATA_STORE).delete(`restore:${restoreId}`);
  await done;
  return true;
}

export async function commitStagedKnowledgeRestore(restoreId) {
  if (typeof restoreId !== 'string' || !restoreId.startsWith('restore-')) {
    throw new TypeError('Mã phiên khôi phục không hợp lệ.');
  }
  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(
    [KNOWLEDGE_STORE, KNOWLEDGE_RESTORE_STAGING_STORE, KNOWLEDGE_METADATA_STORE],
    'readwrite'
  );
  const done = transactionDone(transaction);
  const knowledge = transaction.objectStore(KNOWLEDGE_STORE);
  const staging = transaction.objectStore(KNOWLEDGE_RESTORE_STAGING_STORE);
  const metadata = transaction.objectStore(KNOWLEDGE_METADATA_STORE);
  const journalRequest = metadata.get(`restore:${restoreId}`);

  journalRequest.onsuccess = () => {
    const journal = journalRequest.result?.value;
    if (!journal || journal.state !== 'staged') {
      transaction.abort();
      return;
    }
    const countRequest = staging.index('restoreId').count(IDBKeyRange.only(restoreId));
    countRequest.onerror = () => transaction.abort();
    countRequest.onsuccess = () => {
      if (countRequest.result !== journal.records) {
        transaction.abort();
        return;
      }
      const clearRequest = knowledge.clear();
      clearRequest.onerror = () => transaction.abort();
      clearRequest.onsuccess = () => {
        const cursorRequest = staging.index('restoreId')
          .openCursor(IDBKeyRange.only(restoreId));
        cursorRequest.onsuccess = () => {
          const cursor = cursorRequest.result;
          if (!cursor) {
            metadata.put({
              key: 'restore:last-success',
              value: { restoreId, records: journal.records, completedAt: new Date().toISOString() },
              updatedAt: new Date().toISOString(),
            });
            metadata.delete(`restore:${restoreId}`);
            return;
          }
          knowledge.put(cursor.value.record);
          cursor.delete();
          cursor.continue();
        };
        cursorRequest.onerror = () => transaction.abort();
      };
    };
  };
  journalRequest.onerror = () => transaction.abort();

  try {
    await done;
    return { restoreId, committed: true };
  } catch (error) {
    // IndexedDB guarantees the clear+insert transaction is atomic. If quota,
    // corruption, or tab termination aborts it, the pre-restore store survives.
    throw error;
  }
}

export async function getKnowledgeRestoreStatus(restoreId) {
  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(KNOWLEDGE_METADATA_STORE, 'readonly');
  const done = transactionDone(transaction);
  const request = transaction.objectStore(KNOWLEDGE_METADATA_STORE).get(`restore:${restoreId}`);
  const result = await new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result?.value);
    request.onerror = () => reject(request.error);
  });
  await done;
  return result || null;
}


export async function cleanupIncompleteKnowledgeRestores({ olderThanMs = 24 * 60 * 60 * 1000 } = {}) {
  if (!Number.isFinite(olderThanMs) || olderThanMs < 0) {
    throw new RangeError('olderThanMs phải là số không âm.');
  }
  const database = await openKnowledgeDatabase();
  const read = database.transaction(KNOWLEDGE_METADATA_STORE, 'readonly');
  const readDone = transactionDone(read);
  const all = await new Promise((resolve, reject) => {
    const request = read.objectStore(KNOWLEDGE_METADATA_STORE).getAll();
    request.onsuccess = () => resolve(request.result || []);
    request.onerror = () => reject(request.error);
  });
  await readDone;
  const cutoff = Date.now() - olderThanMs;
  const staleIds = new Set(all
    .map((entry) => entry.value)
    .filter((value) => value?.state === 'receiving' &&
      Date.parse(value.startedAt || '') < cutoff)
    .map((value) => value.restoreId)
    .filter(Boolean));
  if (!staleIds.size) return 0;

  const transaction = database.transaction(
    [KNOWLEDGE_RESTORE_STAGING_STORE, KNOWLEDGE_METADATA_STORE],
    'readwrite'
  );
  const done = transactionDone(transaction);
  const staging = transaction.objectStore(KNOWLEDGE_RESTORE_STAGING_STORE);
  const request = staging.openCursor();
  request.onsuccess = () => {
    const cursor = request.result;
    if (!cursor) return;
    if (staleIds.has(cursor.value.restoreId)) cursor.delete();
    cursor.continue();
  };
  const metadata = transaction.objectStore(KNOWLEDGE_METADATA_STORE);
  for (const restoreId of staleIds) metadata.delete(`restore:${restoreId}`);
  await done;
  return staleIds.size;
}
