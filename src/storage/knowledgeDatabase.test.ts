import 'fake-indexeddb/auto';
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  countKnowledgeRecords,
  clearPretrainedEmbeddingIndex,
  createKnowledgeReviewProposal,
  deleteKnowledgeDatabase,
  deleteKnowledgeRecord,
  getKnowledgePage,
  getKnowledgeMetadata,
  getKnowledgeReviewPage,
  getKnowledgeVersions,
  getKnowledgeVersionPage,
  mergeKnowledgeHistory,
  getKnowledgeReviewProposals,
  KNOWLEDGE_DB_NAME,
  KNOWLEDGE_STORE,
  openKnowledgeDatabase,
  listKnowledgeRecords,
  normalizeKnowledgeRecord,
  removeKnowledgePack,
  resolveKnowledgeReviewProposal,
  replaceKnowledgePack,
  putKnowledgeRecord,
  putKnowledgeRecords,
  replaceKnowledgeSource,
  setKnowledgeMetadata,
  searchKnowledgeCandidates,
  searchKnowledgeVectors,
} from './knowledgeDatabase.js';

beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('upgrades an existing version-one index without losing knowledge', async () => {
  await new Promise<void>((resolve, reject) => {
    const request = indexedDB.open(KNOWLEDGE_DB_NAME, 1);
    request.onupgradeneeded = () => {
      const store = request.result.createObjectStore(KNOWLEDGE_STORE, {
        keyPath: ['source', 'id'],
      });
      store.createIndex('source', 'source', { unique: false });
      store.createIndex('normalizedQuestion', 'normalizedQuestion', { unique: false });
      store.createIndex('normalizedAliases', 'normalizedAliases', { unique: false, multiEntry: true });
      store.createIndex('tokens', 'tokens', { unique: false, multiEntry: true });
      store.createIndex('categoryId', 'categoryId', { unique: false });
      store.createIndex('packId', 'packId', { unique: false });
      store.createIndex('status', 'status', { unique: false });
      store.put({
        id: 'legacy-indexed',
        source: 'learned',
        question: 'Kiến thức có từ phiên bản cũ',
        answer: 'Không bị mất sau khi nâng cấp.',
        normalizedQuestion: 'kien thuc co tu phien ban cu',
        normalizedAliases: [],
        tokens: ['kien', 'thuc', 'phien', 'ban', 'cu'],
        categoryId: 'general',
        packId: null,
        status: 'approved',
      });
    };
    request.onsuccess = () => {
      request.result.close();
      resolve();
    };
    request.onerror = () => reject(request.error);
  });

  const database = await openKnowledgeDatabase();
  assert.equal(database.version, 13);
  assert.equal(database.transaction(KNOWLEDGE_STORE).objectStore(KNOWLEDGE_STORE)
    .indexNames.contains('normalizedQuestionSource'), true);
  assert.equal(database.transaction(KNOWLEDGE_STORE).objectStore(KNOWLEDGE_STORE)
    .indexNames.contains('normalizedQuestion'), false);

  const results = await searchKnowledgeCandidates('Kiến thức có từ phiên bản cũ');
  assert.equal(results.some((record) => record.id === 'legacy-indexed'), true);
  const accentlessResults = await searchKnowledgeCandidates('Kien thuc co tu phien ban cu');
  assert.equal(accentlessResults.some((record) => record.id === 'legacy-indexed'), true);
  const page = await getKnowledgePage({
    source: 'learned',
    query: 'Kien thuc co tu phien ban cu',
    limit: 1,
  });
  assert.equal(page.records[0].question, 'Kiến thức có từ phiên bản cũ');
  const versions = await getKnowledgeVersions('legacy-indexed');
  assert.equal(versions.length, 1);
  assert.equal(versions[0].versionId, 'baseline-v11');
  assert.equal(versions[0].content.answer, 'Không bị mất sau khi nâng cấp.');
});

test('keeps previous knowledge versions when a record is updated or deleted', async () => {
  await putKnowledgeRecord({
    id: 'versioned-entry',
    question: 'Câu hỏi phiên bản',
    answer: 'Nội dung cũ.',
  }, { source: 'learned' });
  await putKnowledgeRecord({
    id: 'versioned-entry',
    question: 'Câu hỏi phiên bản',
    answer: 'Nội dung mới.',
  }, { source: 'learned' });

  const updatedVersions = await getKnowledgeVersions('versioned-entry');
  assert.equal(updatedVersions.length, 2);
  assert.equal(updatedVersions[0].content.answer, 'Nội dung cũ.');
  assert.equal(updatedVersions[0].status, 'superseded');
  assert.equal(updatedVersions[1].content.answer, 'Nội dung mới.');
  assert.equal(updatedVersions[1].status, 'active');

  await deleteKnowledgeRecord('versioned-entry', { source: 'learned' });
  const afterDelete = await getKnowledgeVersions('versioned-entry');
  assert.equal(afterDelete.length, 2);
  assert.ok(afterDelete.every((version: { status: string }) => version.status === 'superseded'));
});

test('merges imported history without overwriting existing versions or review decisions', async () => {
  await putKnowledgeRecord({
    id: 'merge-history',
    question: 'Câu hỏi lịch sử?',
    answer: 'Nội dung gốc.',
  }, { source: 'learned' });
  const proposal = await createKnowledgeReviewProposal({
    recordId: 'merge-history',
    source: 'learned',
    proposedRecord: {
      id: 'merge-history',
      question: 'Câu hỏi lịch sử?',
      answer: 'Nội dung đề xuất.',
    },
    similarity: 0.9,
  });
  await resolveKnowledgeReviewProposal(proposal.proposalId, 'reject');
  await putKnowledgeRecord({
    id: 'merge-history',
    question: 'Câu hỏi lịch sử?',
    answer: 'Nội dung mới.',
  }, { source: 'learned' });
  const importedVersions = await getKnowledgeVersions('merge-history');
  const importedProposal = { ...proposal, status: 'pending_review' };

  await mergeKnowledgeHistory({ versions: importedVersions, reviews: [importedProposal] });
  const reviews = await getKnowledgeReviewProposals({ status: 'rejected' });
  assert.equal(reviews.length, 1);
  assert.equal(reviews[0].proposalId, proposal.proposalId);

  const firstVersionPage = await getKnowledgeVersionPage({ limit: 1 });
  assert.equal(firstVersionPage.records.length, 1);
  if (firstVersionPage.hasMore) {
    const nextVersionPage = await getKnowledgeVersionPage({
      afterKey: firstVersionPage.nextCursor,
      limit: 1,
    });
    assert.notEqual(nextVersionPage.records[0].versionId, firstVersionPage.records[0].versionId);
  }
  const reviewPage = await getKnowledgeReviewPage({ limit: 1 });
  assert.equal(reviewPage.records.length, 1);

  await assert.rejects(mergeKnowledgeHistory({
    versions: [{
      ...importedVersions[0],
      content: { ...importedVersions[0].content, answer: 'Không được phép ghi đè.' },
    }],
    reviews: [],
  }));
  assert.equal((await getKnowledgeVersions('merge-history'))[0].content.answer, 'Nội dung gốc.');
});

test('builds source-scoped token postings for keyset text filtering', async () => {
  await putKnowledgeRecord({
    id: 'source-token-record',
    question: 'Tìm kiếm chỉ mục văn bản',
    answer: 'Dùng danh sách posting theo nguồn và token.',
  }, { source: 'learned' });

  const database = await openKnowledgeDatabase();
  const transaction = database.transaction(KNOWLEDGE_STORE, 'readonly');
  const store = transaction.objectStore(KNOWLEDGE_STORE);
  assert.equal(store.indexNames.contains('sourceTokenIds'), true);
  const record = await new Promise<{ sourceTokenIds: string[] }>((resolve, reject) => {
    const request = store.get(['learned', 'source-token-record']);
    request.onsuccess = () => resolve(request.result as { sourceTokenIds: string[] });
    request.onerror = () => reject(request.error);
  });
  assert.ok(record.sourceTokenIds.includes('learned|dùng|source-token-record'));
});

test('persists migration metadata independently from knowledge records', async () => {
  assert.equal(await getKnowledgeMetadata('legacy-learned-migration-v1'), undefined);
  await setKnowledgeMetadata('legacy-learned-migration-v1', {
    completed: true,
    imported: 12,
  });
  assert.deepEqual(
    await getKnowledgeMetadata('legacy-learned-migration-v1'),
    { completed: true, imported: 12 }
  );
  assert.equal(await countKnowledgeRecords(), 0);
});

test('removes pretrained vectors and metadata without deleting knowledge or offline indexes', async () => {
  await putKnowledgeRecord({
    id: 'pretrained-remove',
    question: 'Câu hỏi cần giữ lại',
    answer: 'Câu trả lời cần giữ lại.',
  }, { source: 'learned' });

  const database = await openKnowledgeDatabase();
  await new Promise<void>((resolve, reject) => {
    const transaction = database.transaction(KNOWLEDGE_STORE, 'readwrite');
    const store = transaction.objectStore(KNOWLEDGE_STORE);
    const request = store.get(['learned', 'pretrained-remove']);
    request.onsuccess = () => {
      store.put({
        ...request.result,
        pretrainedEmbedding: new Int8Array([1, 2, 3]),
        pretrainedVectorKeys: ['1:+', '2:+'],
        pretrainedEmbeddingVersion: 1,
      });
    };
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error);
    transaction.onerror = () => reject(transaction.error);
  });
  await setKnowledgeMetadata('pretrained-embedding-v1', { ready: true, indexed: 1 });

  assert.deepEqual(await clearPretrainedEmbeddingIndex({ batchSize: 1 }), {
    processed: 1,
    total: 1,
  });

  const page = await getKnowledgePage({ source: 'learned', limit: 1 });
  assert.equal(page.records[0].answer, 'Câu trả lời cần giữ lại.');
  assert.equal('pretrainedEmbedding' in page.records[0], false);
  assert.equal('pretrainedVectorKeys' in page.records[0], false);
  assert.ok(page.records[0].vectorKeys.length > 0);
  assert.equal(await getKnowledgeMetadata('pretrained-embedding-v1'), undefined);
});

test('normalizes a knowledge record without requiring extracted keywords', () => {
  const record = normalizeKnowledgeRecord({
    id: 'short-question',
    question: 'Câu hỏi ngắn?',
    answer: 'Câu trả lời.',
    keywords: [],
  }, 'learned');

  assert.equal(record.normalizedQuestion, 'câu hỏi ngắn');
  assert.deepEqual(record.keywords, []);
  assert.equal(record.status, 'approved');
  assert.equal(record.source, 'learned');
});

test('imports legacy records that only contain keywords and answers', async () => {
  await putKnowledgeRecords([{
    id: 'legacy-language',
    keywords: ['học ngôn ngữ', 'từ vựng'],
    answer: 'Luyện từ vựng theo ngữ cảnh và ôn tập đều đặn.',
  }], { source: 'bundled' });

  const results = await searchKnowledgeCandidates('học ngôn ngữ');
  assert.equal(results.length, 1);
  assert.equal(results[0].id, 'legacy-language');
  assert.equal(results[0].question, 'học ngôn ngữ từ vựng');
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

test('filters text with source-scoped keyset postings and returns stable pages', async () => {
  await putKnowledgeRecords(Array.from({ length: 620 }, (_, index) => ({
    id: `page-${String(index).padStart(4, '0')}`,
    question: `Nội dung chung về kỹ năng học tập số ${index}`,
    answer: index % 3 === 0
      ? 'Kế hoạch học tập ưu tiên thực hành.'
      : 'Nội dung kiểm thử không chứa cụm từ mục tiêu.',
  })), { source: 'learned', batchSize: 100 });

  const first = await getKnowledgePage({
    source: 'learned',
    query: 'ưu tiên thực hành',
    limit: 10,
  });
  assert.equal(first.records.length, 10);
  assert.equal(first.hasMore, true);
  assert.ok(first.nextCursor);

  const second = await getKnowledgePage({
    source: 'learned',
    query: 'ưu tiên thực hành',
    limit: 10,
    afterId: first.nextCursor,
  });
  assert.equal(second.records.length, 10);
  assert.notEqual(second.records[0].id, first.records[0].id);
  assert.ok(second.records.every((record) => record.id > first.nextCursor));
  assert.equal(first.records.some((record) => !record.answer.includes('ưu tiên thực hành')), false);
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
      id: 'language-learning',
      question: 'Học một ngôn ngữ mới như thế nào?',
      answer: 'Luyện tập từng bước và ôn lại kiến thức.',
      categoryId: 'learning-skills',
    },
  ], { source: 'pack', batchSize: 1 });

  const exact = await searchKnowledgeCandidates('XIN CHÀO!');
  assert.equal(exact.length, 1);
  assert.equal(exact[0].id, 'greeting');

  const alias = await searchKnowledgeCandidates('Chào bạn');
  assert.equal(alias.some((item) => item.id === 'greeting'), true);

  const token = await searchKnowledgeCandidates('ngôn ngữ mới');
  assert.equal(token.some((item) => item.id === 'language-learning'), true);
  assert.equal(await countKnowledgeRecords(), 2);
});

test('ranks exact and high-coverage candidates before unrelated higher-priority sources', async () => {
  await putKnowledgeRecord({
    id: 'learned-general',
    question: 'Giao tiếp hiệu quả',
    answer: 'Kiến thức học tổng quát.',
  }, { source: 'learned' });
  await putKnowledgeRecord({
    id: 'pack-exact',
    question: 'Kỹ năng giao tiếp hiệu quả trong công việc',
    answer: 'Kiến thức đã biên tập phù hợp chính xác.',
  }, { source: 'pack' });

  const results = await searchKnowledgeCandidates(
    'Kỹ năng giao tiếp hiệu quả trong công việc'
  );
  assert.equal(results[0].id, 'pack-exact');
  assert.equal(results.some((record) => record.id === 'learned-general'), true);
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

test('retrieves learned exact matches even when bundled records exceed the per-source limit', async () => {
  const bundled = Array.from({ length: 150 }, (_, index) => ({
    id: `bundled-${String(index).padStart(3, '0')}`,
    question: 'Cách giao tiếp trong cuộc họp',
    answer: `Câu trả lời gốc ${index}`,
  }));
  await replaceKnowledgeSource('bundled', bundled);
  await replaceKnowledgeSource('learned', [
    {
      id: 'user-meeting-answer',
      question: 'Cách giao tiếp trong cuộc họp',
      answer: 'Lắng nghe, trình bày rõ ý và tôn trọng lượt nói.',
    },
  ]);

  const results = await searchKnowledgeCandidates('Cách giao tiếp trong cuộc họp');
  assert.equal(
    results.some((record) => record.source === 'learned' &&
      record.answer === 'Lắng nghe, trình bày rõ ý và tôn trọng lượt nói.'),
    true
  );
});

test('replaces and removes one installed pack without affecting other packs', async () => {
  await replaceKnowledgePack('communication.vi', [
    { id: 'greeting', title: 'Chào hỏi', content: 'Chào hỏi phù hợp hoàn cảnh.' },
  ]);
  await replaceKnowledgePack('general.vi', [
    { id: 'gravity', title: 'Trọng lực', content: 'Trọng lực là lực hút giữa các vật có khối lượng.' },
  ]);

  await replaceKnowledgePack('communication.vi', [
    { id: 'listening', title: 'Lắng nghe chủ động', content: 'Tập trung vào người nói và xác nhận điều đã hiểu.' },
  ]);

  const communication = await searchKnowledgeCandidates('Lắng nghe chủ động');
  const oldGreeting = await searchKnowledgeCandidates('Chào hỏi');
  const general = await searchKnowledgeCandidates('Trọng lực');

  assert.equal(communication.some((record) => record.id === 'communication.vi:listening'), true);
  assert.equal(oldGreeting.some((record) => record.id === 'communication.vi:greeting'), false);
  assert.equal(general.some((record) => record.id === 'general.vi:gravity'), true);
  assert.equal(await removeKnowledgePack('communication.vi'), true);
  assert.equal((await searchKnowledgeCandidates('Lắng nghe chủ động')).length, 0);
  assert.equal((await searchKnowledgeCandidates('Trọng lực')).length, 1);
});

test('keeps same IDs when question scopes differ across knowledge sources', async () => {
  await replaceKnowledgeSource('bundled', [
    { id: 'shared-id', question: 'Cách chào hỏi lịch sự', answer: 'Chào hỏi phù hợp hoàn cảnh.' },
  ]);
  await replaceKnowledgeSource('learned', [
    { id: 'shared-id', question: 'Cách xử lý khi bị mất ví', answer: 'Khóa thẻ và liên hệ đơn vị phát hành.' },
  ]);

  const greeting = await searchKnowledgeCandidates('Cách chào hỏi lịch sự');
  const lostWallet = await searchKnowledgeCandidates('Cách xử lý khi bị mất ví');

  assert.equal(greeting.some((record) => record.answer === 'Chào hỏi phù hợp hoàn cảnh.'), true);
  assert.equal(lostWallet.some((record) => record.answer === 'Khóa thẻ và liên hệ đơn vị phát hành.'), true);
  assert.equal(await countKnowledgeRecords(), 2);
});

test('writes, updates, and deletes one learned record without replacing its source', async () => {
  await putKnowledgeRecords([
    { id: 'keep-a', question: 'Câu hỏi A', answer: 'Trả lời A' },
    { id: 'keep-b', question: 'Câu hỏi B', answer: 'Trả lời B' },
  ], { source: 'learned' });

  await putKnowledgeRecord({
    id: 'keep-a',
    question: 'Câu hỏi A đã sửa',
    answer: 'Trả lời A mới',
  }, { source: 'learned' });

  const updated = await searchKnowledgeCandidates('Câu hỏi A đã sửa');
  assert.equal(updated.some((record) => record.answer === 'Trả lời A mới'), true);

  await deleteKnowledgeRecord('keep-a', { source: 'learned' });
  const remaining = await getKnowledgePage({ source: 'learned', limit: 10 });
  assert.deepEqual(remaining.records.map((record) => record.id), ['keep-b']);
});

test('isolates incremental writes and deletes by source when IDs are identical', async () => {
  await putKnowledgeRecord({
    id: 'shared',
    question: 'Câu hỏi nguồn learned',
    answer: 'Đáp án learned',
  }, { source: 'learned' });
  await putKnowledgeRecord({
    id: 'shared',
    question: 'Câu hỏi nguồn custom',
    answer: 'Đáp án custom',
  }, { source: 'custom' });

  await deleteKnowledgeRecord('shared', { source: 'custom' });

  const learned = await getKnowledgePage({ source: 'learned', limit: 10 });
  const custom = await getKnowledgePage({ source: 'custom', limit: 10 });
  assert.equal(learned.records.length, 1);
  assert.equal(learned.records[0].answer, 'Đáp án learned');
  assert.equal(custom.records.length, 0);
});

test('uses keyset cursors to page through large sources without offset scans', async () => {
  await putKnowledgeRecords(Array.from({ length: 37 }, (_, index) => ({
    id: `learned-${String(index).padStart(2, '0')}`,
    question: `Câu hỏi số ${index}`,
    answer: 'Nội dung kiến thức.',
  })), { source: 'learned', batchSize: 10 });

  const first = await getKnowledgePage({ source: 'learned', limit: 10 });
  const second = await getKnowledgePage({
    source: 'learned',
    afterId: first.nextCursor,
    limit: 10,
  });
  const third = await getKnowledgePage({
    source: 'learned',
    afterId: second.nextCursor,
    limit: 10,
  });

  assert.equal(first.records.length, 10);
  assert.equal(first.hasMore, true);
  assert.equal(second.records.length, 10);
  assert.equal(second.records[0].id, 'learned-10');
  assert.equal(third.records[0].id, 'learned-20');
  assert.equal(new Set([
    ...first.records,
    ...second.records,
    ...third.records,
  ].map((record) => record.id)).size, 30);
  assert.equal(third.hasMore, true);

  const finalPage = await getKnowledgePage({
    source: 'learned',
    afterId: third.nextCursor,
    limit: 10,
  });
  assert.equal(finalPage.records.length, 7);
  assert.equal(finalPage.hasMore, false);
  assert.equal(finalPage.nextCursor, null);
});

test('lists knowledge in bounded pages and filters without returning the whole store', async () => {
  await putKnowledgeRecords(Array.from({ length: 37 }, (_, index) => ({
    id: `learned-${String(index).padStart(2, '0')}`,
    question: `Câu hỏi số ${index}`,
    answer: index % 2 === 0 ? 'Chủ đề giao tiếp' : 'Chủ đề tổng quát',
  })), { source: 'learned', batchSize: 7 });

  const firstPage = await listKnowledgeRecords({ source: 'learned', offset: 0, limit: 10 });
  const secondPage = await listKnowledgeRecords({ source: 'learned', offset: 10, limit: 10 });
  const filtered = await listKnowledgeRecords({
    source: 'learned',
    offset: 0,
    limit: 5,
    query: 'giao tiếp',
  });

  assert.equal(firstPage.records.length, 10);
  assert.equal(firstPage.total, 37);
  assert.equal(firstPage.hasMore, true);
  assert.equal(secondPage.records.length, 10);
  assert.notEqual(firstPage.records[0].id, secondPage.records[0].id);
  assert.equal(filtered.total, 19);
  assert.equal(filtered.records.length, 5);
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


test('paginates by stable source-scoped ID cursor without duplicates or skipped records', async () => {
  await putKnowledgeRecords([
    { id: 'a', question: 'Kiến thức A', answer: 'Nội dung A' },
    { id: 'b', question: 'Kiến thức B', answer: 'Nội dung B' },
    { id: 'c', question: 'Kiến thức C', answer: 'Nội dung C' },
    { id: 'd', question: 'Kiến thức D', answer: 'Nội dung D' },
  ], { source: 'learned' });
  await putKnowledgeRecord({
    id: 'a', question: 'Kho tùy chỉnh A', answer: 'Nguồn khác.',
  }, { source: 'custom' });

  const first = await getKnowledgePage({ source: 'learned', limit: 2 });
  const second = await getKnowledgePage({
    source: 'learned', afterId: first.nextCursor, limit: 2,
  });

  assert.deepEqual(first.records.map(({ id }) => id), ['a', 'b']);
  assert.equal(first.hasMore, true);
  assert.equal(first.nextCursor, 'b');
  assert.deepEqual(second.records.map(({ id }) => id), ['c', 'd']);
  assert.equal(second.hasMore, false);
  assert.equal(second.nextCursor, null);
});

test('continues pagination across non-matching records and filters by normalized query', async () => {
  await putKnowledgeRecords([
    { id: 'a', question: 'Nội dung không liên quan', answer: 'Khác.' },
    { id: 'b', question: 'Tư duy giải quyết vấn đề', answer: 'Phân tích từng bước.' },
    { id: 'c', question: 'Cũng không liên quan', answer: 'Khác.' },
    { id: 'd', question: 'Tư duy giải quyết vấn đề khi thiếu dữ kiện', answer: 'Kiểm tra giả định.' },
  ], { source: 'learned' });

  const first = await getKnowledgePage({
    source: 'learned', query: 'TƯ DUY GIẢI QUYẾT VẤN ĐỀ', limit: 1,
  });
  const second = await getKnowledgePage({
    source: 'learned', query: 'tu duy giai quyet van',
    afterId: first.nextCursor, limit: 1,
  });

  assert.deepEqual(first.records.map(({ id }) => id), ['b']);
  assert.equal(first.hasMore, true);
  assert.deepEqual(second.records.map(({ id }) => id), ['d']);
  assert.equal(second.hasMore, false);
});

test('rejects invalid page cursors and page sizes', async () => {
  await assert.rejects(
    getKnowledgePage({ source: 'learned', afterId: '' as any }),
    /Con trỏ phân trang/
  );
  await assert.rejects(
    getKnowledgePage({ source: 'learned', limit: 201 }),
    /Kích thước trang/
  );
});


test('uses the token index for answer-text search and stable filtered pagination', async () => {
  await putKnowledgeRecords([
    { id: 'a', question: 'Câu hỏi thứ nhất', answer: 'Nội dung về phanh ABS an toàn.' },
    { id: 'b', question: 'Câu hỏi thứ hai', answer: 'Nội dung không liên quan.' },
    { id: 'c', question: 'Câu hỏi thứ ba', answer: 'Phanh ABS giúp kiểm soát xe.' },
  ], { source: 'learned' });

  const first = await getKnowledgePage({
    source: 'learned',
    query: 'phanh ABS',
    limit: 1,
  });
  const second = await getKnowledgePage({
    source: 'learned',
    query: 'phanh ABS',
    afterId: first.nextCursor,
    limit: 1,
  });

  assert.deepEqual(first.records.map((record) => record.id), ['a']);
  assert.equal(first.hasMore, true);
  assert.deepEqual(second.records.map((record) => record.id), ['c']);
  assert.equal(second.hasMore, false);
});


test('performs local offline vector similarity retrieval from the indexed vector-key postings', async () => {
  await putKnowledgeRecords([
    { id: 'language', question: 'Học ngôn ngữ qua thực hành', answer: 'Luyện nghe, nói, đọc và viết đều đặn.' },
    { id: 'weather', question: 'Dự báo thời tiết ngày mai', answer: 'Trời có thể có mưa.' },
  ], { source: 'learned' });

  const results = await searchKnowledgeVectors('học ngôn ngữ qua thực hành', {
    limit: 10,
    minScore: -1,
  });
  assert.equal(results.length > 0, true);
  assert.equal(results[0].record.id, 'language');
  assert.equal(results[0].score > 0, true);
});
