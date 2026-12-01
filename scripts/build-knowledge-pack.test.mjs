import test from 'node:test';
import assert from 'node:assert/strict';
import { buildKnowledgePack, validatePackRecords } from './build-knowledge-pack.mjs';

const validRecord = {
  id: 'conversation-greeting-001',
  title: 'Mở đầu cuộc trò chuyện lịch sự',
  content: 'Có thể bắt đầu bằng lời chào phù hợp với thời điểm và mối quan hệ.',
  categoryId: 'communication',
  status: 'published',
  trustLevel: 'curated',
  provenance: {
    type: 'authored',
    reference: 'Demi editorial team: communication guide v1',
    license: 'CC-BY-4.0',
  },
};

test('builds a JSONL pack and deterministic SHA-256 manifest', () => {
  const first = buildKnowledgePack([validRecord], {
    packId: 'communication.vi',
    locale: 'vi',
    categoryId: 'communication',
  });
  const second = buildKnowledgePack([validRecord], {
    packId: 'communication.vi',
    locale: 'vi',
    categoryId: 'communication',
  });

  assert.equal(first.manifest.recordCount, 1);
  assert.equal(first.manifest.format, 'jsonl');
  assert.equal(first.manifest.sha256, second.manifest.sha256);
  assert.equal(first.jsonl.endsWith('\n'), true);
});

test('rejects duplicate content, unreviewed records, and missing provenance', () => {
  assert.throws(() => validatePackRecords([
    validRecord,
    { ...validRecord, id: 'conversation-greeting-002' },
  ]), /trùng nội dung/);

  assert.throws(() => validatePackRecords([
    { ...validRecord, status: 'draft' },
  ]), /published/);

  assert.throws(() => validatePackRecords([
    { ...validRecord, provenance: undefined },
  ]), /nguồn gốc/);
});

test('rejects duplicate IDs and invalid pack metadata', () => {
  assert.throws(() => validatePackRecords([
    validRecord,
    { ...validRecord, title: 'Một kiến thức khác', id: validRecord.id },
  ]), /ID.*trùng/);

  assert.throws(() => buildKnowledgePack([validRecord], {
    packId: '../unsafe',
    locale: 'vi',
    categoryId: 'communication',
  }), /packId/);

  assert.throws(() => buildKnowledgePack([
    { ...validRecord, id: 'x'.repeat(160) },
  ], {
    packId: 'communication.vi',
    locale: 'vi',
    categoryId: 'communication',
  }), /ID bản ghi/);
});
