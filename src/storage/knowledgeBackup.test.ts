import 'fake-indexeddb/auto';
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  deleteKnowledgeDatabase,
  putKnowledgeRecords,
  countKnowledgeRecords,
  searchKnowledgeCandidates,
  createKnowledgeReviewProposal,
  getKnowledgeReviewProposals,
  getKnowledgeVersions,
  openKnowledgeDatabase,
} from './knowledgeDatabase.js';
import {
  createKnowledgeBackupStream,
  stageKnowledgeRestore,
  commitStagedKnowledgeRestore,
  getKnowledgeRestoreStatus,
  cleanupIncompleteKnowledgeRestores,
} from './knowledgeBackup.js';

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
  clearHistory.objectStore('knowledgeVersions').clear();
  clearHistory.objectStore('knowledgeReviews').clear();
  await new Promise((resolve, reject) => {
    clearHistory.oncomplete = resolve;
    clearHistory.onerror = () => reject(clearHistory.error);
    clearHistory.onabort = () => reject(clearHistory.error);
  });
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


test('cleans abandoned receiving sessions but preserves validated staged restores', async () => {
  const database = await (await import('./knowledgeDatabase.js')).openKnowledgeDatabase();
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
  await new Promise((resolve, reject) => {
    transaction.oncomplete = resolve;
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error);
  });

  assert.equal(await cleanupIncompleteKnowledgeRestores(), 1);
  const check = database.transaction(['metadata', 'restoreStaging'], 'readonly');
  const metadata = await new Promise((resolve, reject) => {
    const request = check.objectStore('metadata').get('restore:restore-abandoned');
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  const staged = await new Promise((resolve, reject) => {
    const request = check.objectStore('restoreStaging').get(['restore-abandoned', 'learned', 'orphan']);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  assert.equal(metadata, undefined);
  assert.equal(staged, undefined);
});


test('keeps the active database unchanged when staging hits a quota error', async () => {
  await putKnowledgeRecords([
    { id: 'live', question: 'Dữ liệu đang hoạt động', answer: 'Phải được giữ nguyên.' },
  ], { source: 'learned' });
  const backup = await backupText();
  const prototype = IDBObjectStore.prototype;
  const originalPut = prototype.put;
  prototype.put = function (...args) {
    if (this.name === 'restoreStaging') {
      throw new DOMException('Simulated storage quota exceeded', 'QuotaExceededError');
    }
    return originalPut.apply(this, args);
  };
  try {
    await assert.rejects(
      stageKnowledgeRestore(new Blob([backup])),
      /quota|Quota/i
    );
  } finally {
    prototype.put = originalPut;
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
  const originalClear = prototype.clear;
  prototype.clear = function (...args) {
    const request = originalClear.apply(this, args);
    if (this.name === 'knowledge') {
      queueMicrotask(() => this.transaction.abort());
    }
    return request;
  };
  try {
    await assert.rejects(commitStagedKnowledgeRestore(staged.restoreId));
  } finally {
    prototype.clear = originalClear;
  }
  assert.equal(await countKnowledgeRecords(), 2);
  assert.equal((await searchKnowledgeCandidates('Bản ghi phát sinh')).some((item) => item.id === 'new-live'), true);
});
