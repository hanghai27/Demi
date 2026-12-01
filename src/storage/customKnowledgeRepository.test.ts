import 'fake-indexeddb/auto';
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { deleteKnowledgeDatabase } from './knowledgeDatabase.js';
import {
  getAllCustomKnowledge,
  getCustomKnowledgeCount,
  getCustomKnowledgePage,
  initializeCustomKnowledgeRepository,
  replaceAllCustomKnowledge,
} from './customKnowledgeRepository.js';

beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('migrates legacy custom entries once and preserves existing IndexedDB records', async () => {
  const legacyEntries = [
    { id: 'custom-a', keywords: ['câu hỏi A'], answer: 'Trả lời A' },
    { id: 'custom-b', keywords: ['câu hỏi B'], answer: 'Trả lời B' },
  ];

  assert.equal(await initializeCustomKnowledgeRepository({
    legacyEntries,
    baseSignature: 'base-v1',
  }), 2);

  await initializeCustomKnowledgeRepository({
    legacyEntries: [{ id: 'later', keywords: ['không nhập lại'], answer: 'không nhập' }],
    baseSignature: 'base-v2',
  });

  const records = await getAllCustomKnowledge();
  assert.deepEqual(records.map((record) => record.id), ['custom-a', 'custom-b']);
  assert.equal(records[0].answer, 'Trả lời A');
});

test('supports paginated reads and replacing custom knowledge', async () => {
  await initializeCustomKnowledgeRepository({ legacyEntries: [] });
  await replaceAllCustomKnowledge(Array.from({ length: 225 }, (_, index) => ({
    id: `custom-${String(index).padStart(3, '0')}`,
    question: `Câu hỏi tùy chỉnh ${index}`,
    keywords: [`câu hỏi tùy chỉnh ${index}`],
    answer: `Câu trả lời ${index}`,
  })));

  const first = await getCustomKnowledgePage({ limit: 100 });
  const second = await getCustomKnowledgePage({
    afterId: first.nextCursor,
    limit: 100,
  });

  assert.equal(await getCustomKnowledgeCount(), 225);
  assert.equal(first.records.length, 100);
  assert.equal(second.records[0].id, 'custom-100');
  assert.equal((await getAllCustomKnowledge()).length, 225);
});
