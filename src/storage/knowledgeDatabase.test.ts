import 'fake-indexeddb/auto';
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  countKnowledgeRecords,
  deleteKnowledgeDatabase,
  normalizeKnowledgeRecord,
  putKnowledgeRecords,
  replaceKnowledgeSource,
  searchKnowledgeCandidates,
} from './knowledgeDatabase.js';

beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('normalizes a knowledge record without requiring extracted keywords', () => {
  const record = normalizeKnowledgeRecord({
    id: 'short-question',
    question: 'Câu hỏi ngắn?',
    answer: 'Câu trả lời.',
    keywords: [],
  }, 'learned');

  assert.equal(record.normalizedQuestion, 'cau hoi ngan');
  assert.deepEqual(record.keywords, []);
  assert.equal(record.status, 'approved');
  assert.equal(record.source, 'learned');
});

test('imports legacy traffic records that only contain keywords and answers', async () => {
  await putKnowledgeRecords([{
    id: 'legacy-traffic',
    keywords: ['xe máy', 'đội mũ bảo hiểm'],
    answer: 'Luôn đội mũ bảo hiểm đạt chuẩn.',
  }], { source: 'bundled' });

  const results = await searchKnowledgeCandidates('đội mũ bảo hiểm');
  assert.equal(results.length, 1);
  assert.equal(results[0].id, 'legacy-traffic');
  assert.equal(results[0].question, 'xe máy đội mũ bảo hiểm');
});

test('keeps draft, rejected, and archived knowledge out of published search', async () => {
  await putKnowledgeRecords([
    { id: 'draft', question: 'Bản nháp kiến thức', answer: 'Nội dung nháp', status: 'draft' },
    { id: 'rejected', question: 'Kiến thức bị từ chối', answer: 'Nội dung bị từ chối', status: 'rejected' },
    { id: 'published', question: 'Kiến thức đã duyệt', answer: 'Nội dung đã duyệt', status: 'approved' },
  ], { source: 'pack' });

  const draft = await searchKnowledgeCandidates('Bản nháp kiến thức');
  const rejected = await searchKnowledgeCandidates('Kiến thức bị từ chối');
  const published = await searchKnowledgeCandidates('Kiến thức đã duyệt');
  assert.equal(draft.some((record) => record.id === 'draft'), false);
  assert.equal(rejected.some((record) => record.id === 'rejected'), false);
  assert.equal(published.some((record) => record.id === 'published'), true);
});

test('stores and retrieves records by exact question, aliases, and indexed tokens', async () => {
  await putKnowledgeRecords([
    {
      id: 'greeting',
      question: 'Xin chào',
      aliases: ['Chào bạn'],
      answer: 'Xin chào! Mình có thể giúp gì?',
    },
    {
      id: 'road-safety',
      question: 'Đi xe máy trời mưa cần chú ý gì?',
      answer: 'Giảm tốc độ và giữ khoảng cách an toàn.',
      categoryId: 'traffic-safety',
    },
  ], { source: 'pack', batchSize: 1 });

  const exact = await searchKnowledgeCandidates('XIN CHÀO!');
  assert.equal(exact.length, 1);
  assert.equal(exact[0].id, 'greeting');

  const alias = await searchKnowledgeCandidates('Chào bạn');
  assert.equal(alias.some((item) => item.id === 'greeting'), true);

  const token = await searchKnowledgeCandidates('xe máy trời mưa');
  assert.equal(token.some((item) => item.id === 'road-safety'), true);
  assert.equal(await countKnowledgeRecords(), 2);
});

test('replaces one source atomically and preserves other knowledge sources', async () => {
  await replaceKnowledgeSource('bundled', [
    { id: 'base-1', question: 'Câu hỏi gốc', answer: 'Trả lời gốc' },
  ]);
  await replaceKnowledgeSource('learned', [
    { id: 'learned-1', question: 'Câu hỏi học', answer: 'Trả lời học' },
  ]);
  await replaceKnowledgeSource('bundled', [
    { id: 'base-2', question: 'Câu hỏi mới', answer: 'Trả lời mới' },
  ]);

  assert.equal(await countKnowledgeRecords(), 2);
  const candidates = await searchKnowledgeCandidates('câu hỏi');
  assert.deepEqual(new Set(candidates.map((item) => item.id)), new Set(['base-2', 'learned-1']));
});

test('rejects invalid records before writing any data', async () => {
  await assert.rejects(
    putKnowledgeRecords([
      { id: 'valid', question: 'Câu hỏi', answer: 'Trả lời' },
      { id: '', question: 'Sai', answer: 'Không hợp lệ' },
    ]),
    /ID không được để trống/
  );
  assert.equal(await countKnowledgeRecords(), 0);
  await assert.rejects(
    putKnowledgeRecords([{ id: '   ', question: 'Không có ID', answer: 'Không hợp lệ' }]),
    /ID không được để trống/
  );
});

test('prefers learned overrides when multiple sources share an ID', async () => {
  await replaceKnowledgeSource('bundled', [
    { id: 'same-id', question: 'Câu hỏi', answer: 'Trả lời gốc' },
  ]);
  await replaceKnowledgeSource('learned', [
    { id: 'same-id', question: 'Câu hỏi', answer: 'Trả lời đã học' },
  ]);

  const candidates = await searchKnowledgeCandidates('Câu hỏi');
  assert.equal(candidates.length, 1);
  assert.equal(candidates[0].answer, 'Trả lời đã học');
});
