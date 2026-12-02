import 'fake-indexeddb/auto';
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  deleteKnowledgeDatabase,
  getKnowledgeMetadata,
  putKnowledgeRecord,
} from './knowledgeDatabase.js';
import {
  createLearnedKnowledgeReviewProposal,
  getAllLearnedKnowledge,
  getLearnedKnowledgeCount,
  getLearnedKnowledgePage,
  getLearnedKnowledgeVersions,
  getPendingLearnedKnowledgeReviews,
  initializeLearnedKnowledgeRepository,
  removeLearnedKnowledgeRecord,
  replaceAllLearnedKnowledge,
  resolveLearnedKnowledgeReview,
  saveLearnedKnowledgeRecord,
} from './learnedKnowledgeRepository.js';

beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('migrates legacy learned entries once into IndexedDB', async () => {
  const legacyEntries = [
    { id: 'legacy-a', question: 'Câu hỏi cũ A', answer: 'Trả lời A' },
    { id: 'legacy-b', question: 'Câu hỏi cũ B', answer: 'Trả lời B' },
  ];

  assert.equal(await initializeLearnedKnowledgeRepository({ legacyEntries }), 2);
  assert.equal(await initializeLearnedKnowledgeRepository({
    legacyEntries: [{ id: 'must-not-import', question: 'Không nhập lại', answer: 'Không nhập' }],
  }), 2);

  const records = await getAllLearnedKnowledge();
  assert.deepEqual(records.map((record) => record.id), ['legacy-a', 'legacy-b']);
  assert.deepEqual(await getKnowledgeMetadata('legacy-learned-migration-v1'), {
    completed: true,
    imported: 2,
    completedAt: (await getKnowledgeMetadata('legacy-learned-migration-v1')).completedAt,
  });
});

test('merges missing legacy IDs without overwriting existing IndexedDB records', async () => {
  await putKnowledgeRecord({
    id: 'existing',
    question: 'Bản ghi đã có',
    answer: 'Dữ liệu IndexedDB mới hơn.',
  }, { source: 'learned' });

  await initializeLearnedKnowledgeRepository({
    legacyEntries: [
      { id: 'existing', question: 'Bản ghi cũ', answer: 'Không được ghi đè.' },
      { id: 'missing', question: 'Bản ghi còn thiếu', answer: 'Được nhập bổ sung.' },
    ],
  });

  const records = await getAllLearnedKnowledge();
  assert.equal(records.length, 2);
  assert.equal(records.find((record) => record.id === 'existing').answer, 'Dữ liệu IndexedDB mới hơn.');
  assert.equal(records.find((record) => record.id === 'missing').answer, 'Được nhập bổ sung.');
});

test('supports incremental CRUD without rewriting the full learned source', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  await saveLearnedKnowledgeRecord({
    id: 'new-entry',
    question: 'Kiến thức mới',
    answer: 'Nội dung mới',
  });
  await saveLearnedKnowledgeRecord({
    id: 'new-entry',
    question: 'Kiến thức đã cập nhật',
    answer: 'Nội dung cập nhật',
  });

  assert.equal(await getLearnedKnowledgeCount(), 1);
  assert.equal((await getAllLearnedKnowledge())[0].answer, 'Nội dung cập nhật');

  await removeLearnedKnowledgeRecord('new-entry');
  assert.equal(await getLearnedKnowledgeCount(), 0);
});

test('review rejection preserves the original and acceptance creates a retained version', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  const original = {
    id: 'review-entry',
    question: 'Câu hỏi đang lưu',
    answer: 'Câu trả lời gốc.',
  };
  await saveLearnedKnowledgeRecord(original);

  const rejectedProposal = await createLearnedKnowledgeReviewProposal({
    recordId: original.id,
    proposedRecord: { ...original, answer: 'Câu trả lời bị từ chối.' },
    similarity: 0.9,
  });
  assert.ok(rejectedProposal);
  assert.equal((await getAllLearnedKnowledge())[0].answer, original.answer);
  assert.equal((await getPendingLearnedKnowledgeReviews()).length, 1);
  assert.deepEqual(
    await resolveLearnedKnowledgeReview(rejectedProposal.proposalId, 'reject'),
    { status: 'rejected' }
  );
  assert.equal((await getAllLearnedKnowledge())[0].answer, original.answer);

  const acceptedProposal = await createLearnedKnowledgeReviewProposal({
    recordId: original.id,
    proposedRecord: { ...original, answer: 'Câu trả lời được duyệt.' },
    similarity: 0.95,
  });
  assert.ok(acceptedProposal);
  const resolution = await resolveLearnedKnowledgeReview(acceptedProposal.proposalId, 'accept');
  assert.ok(resolution);
  assert.equal(resolution.status, 'accepted');
  assert.equal((await getAllLearnedKnowledge())[0].answer, 'Câu trả lời được duyệt.');

  const versions = await getLearnedKnowledgeVersions(original.id);
  assert.equal(versions.length, 2);
  assert.ok(versions.some((version: { content: { answer: string } }) =>
    version.content.answer === original.answer));
  assert.ok(versions.some((version: { content: { answer: string } }) =>
    version.content.answer === 'Câu trả lời được duyệt.'));
  assert.equal((await getPendingLearnedKnowledgeReviews()).length, 0);
});

test('a stale review proposal cannot overwrite a record changed after proposal creation', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  await saveLearnedKnowledgeRecord({
    id: 'stale-review',
    question: 'Câu hỏi cũ',
    answer: 'Nội dung gốc.',
  });
  const proposal = await createLearnedKnowledgeReviewProposal({
    recordId: 'stale-review',
    proposedRecord: {
      id: 'stale-review',
      question: 'Câu hỏi cũ',
      answer: 'Nội dung đề xuất.',
    },
    similarity: 0.9,
  });
  assert.ok(proposal);

  await saveLearnedKnowledgeRecord({
    id: 'stale-review',
    question: 'Câu hỏi cũ',
    answer: 'Nội dung đã đổi trong lúc chờ duyệt.',
  });

  assert.deepEqual(
    await resolveLearnedKnowledgeReview(proposal.proposalId, 'accept'),
    { status: 'stale' }
  );
  assert.equal((await getAllLearnedKnowledge())[0].answer, 'Nội dung đã đổi trong lúc chờ duyệt.');
});

test('provides bounded learned-knowledge pages and full export iteration', async () => {
  await initializeLearnedKnowledgeRepository({ legacyEntries: [] });
  await replaceAllLearnedKnowledge(Array.from({ length: 425 }, (_, index) => ({
    id: `entry-${String(index).padStart(3, '0')}`,
    question: `Câu hỏi ${index}`,
    answer: `Nội dung ${index}`,
  })));

  const first = await getLearnedKnowledgePage({ limit: 100 });
  const second = await getLearnedKnowledgePage({
    afterId: first.nextCursor,
    limit: 100,
  });
  const all = await getAllLearnedKnowledge();

  assert.equal(first.records.length, 100);
  assert.equal(second.records[0].id, 'entry-100');
  assert.equal(all.length, 425);
  assert.equal(new Set(all.map((record) => record.id)).size, 425);
});
