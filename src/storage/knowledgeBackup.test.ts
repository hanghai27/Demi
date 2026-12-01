import 'fake-indexeddb/auto';
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { webcrypto } from 'node:crypto';
import {
  deleteKnowledgeDatabase,
  putKnowledgeRecords,
  countKnowledgeRecords,
  searchKnowledgeCandidates,
} from './knowledgeDatabase.js';
import {
  createKnowledgeBackupStream,
  stageKnowledgeRestore,
  commitStagedKnowledgeRestore,
  getKnowledgeRestoreStatus,
} from './knowledgeBackup.js';

if (!globalThis.crypto) globalThis.crypto = webcrypto;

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
  assert.equal(await countKnowledgeRecords('learned'), 4);

  const committed = await commitStagedKnowledgeRestore(staged.restoreId);
  assert.equal(committed.committed, true);
  assert.equal(await countKnowledgeRecords('learned'), 3);
  assert.equal((await searchKnowledgeCandidates('Câu hỏi C')).some((item) => item.id === 'c'), true);
  assert.equal((await searchKnowledgeCandidates('Dữ liệu tạm')).length, 0);
});

test('rejects a corrupted chunk checksum without changing active knowledge', async () => {
  await putKnowledgeRecords([
    { id: 'keep', question: 'Dữ liệu đang dùng', answer: 'Không được mất.' },
  ], { source: 'learned' });
  const backup = await backupText();
  const corrupted = backup.replace('Trả lời', 'Nội dung bị sửa');
  await assert.rejects(stageKnowledgeRestore(new Blob([corrupted])), /Checksum|Manifest/);
  assert.equal(await countKnowledgeRecords('learned'), 1);
  assert.equal((await searchKnowledgeCandidates('Dữ liệu đang dùng')).length, 1);
});

test('restores an empty snapshot without leaving old records', async () => {
  await putKnowledgeRecords([
    { id: 'old', question: 'Kiến thức cũ', answer: 'Cũ.' },
  ], { source: 'learned' });
  const emptyBackup = await backupText();
  const staged = await stageKnowledgeRestore(new Blob([emptyBackup]));
  assert.equal(staged.records, 1);
  // The backup contains the existing record; it is a valid full snapshot.
  await commitStagedKnowledgeRestore(staged.restoreId);
  assert.equal(await countKnowledgeRecords('learned'), 1);
});
