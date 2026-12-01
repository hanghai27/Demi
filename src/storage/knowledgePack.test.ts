import 'fake-indexeddb/auto';
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  deleteKnowledgeDatabase,
  searchKnowledgeCandidates,
} from './knowledgeDatabase.js';
import {
  installKnowledgePack,
  parseKnowledgePackJsonl,
  sha256Hex,
} from './knowledgePack.js';

beforeEach(async () => {
  await deleteKnowledgeDatabase();
});

test('parses JSONL pack records and applies manifest metadata', () => {
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: 'a'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  const records = parseKnowledgePackJsonl(
    JSON.stringify({ id: 'greeting', title: 'Chào hỏi', content: 'Chào hỏi lịch sự.', status: 'published', trustLevel: 'curated', provenance: { type: 'authored', reference: 'Test editorial source', license: 'CC-BY-4.0' } }),
    manifest
  );
  assert.equal(records[0].locale, 'vi');
  assert.equal(records[0].categoryId, 'communication');
  assert.equal(records[0].title, 'Chào hỏi');
});

test('rejects empty packs, duplicate IDs, and duplicate normalized knowledge', () => {
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: 'a'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  assert.throws(() => parseKnowledgePackJsonl('', { ...manifest, recordCount: 0 }), /Số bản ghi/);

  const base = {
    status: 'published',
    trustLevel: 'curated',
    provenance: { type: 'authored', reference: 'Editorial source', license: 'CC-BY-4.0' },
  };
  const duplicateId = [
    { ...base, id: 'same', title: 'Tiêu đề thứ nhất', content: 'Nội dung thứ nhất' },
    { ...base, id: 'same', title: 'Tiêu đề thứ hai', content: 'Nội dung thứ hai' },
  ].map((record) => JSON.stringify(record)).join('\n');
  assert.throws(() => parseKnowledgePackJsonl(duplicateId, { ...manifest, recordCount: 2 }), /ID trùng/);

  const duplicateContent = [
    { ...base, id: 'first', title: 'Chào hỏi lịch sự', content: 'Tôn trọng người đối diện.' },
    { ...base, id: 'second', title: 'CHÀO HỎI LỊCH SỰ!', content: 'TÔN TRỌNG NGƯỜI ĐỐI DIỆN.' },
  ].map((record) => JSON.stringify(record)).join('\n');
  assert.throws(() => parseKnowledgePackJsonl(duplicateContent, { ...manifest, recordCount: 2 }), /trùng nội dung/);
});

test('rejects invalid JSONL, unsupported format, and mismatched record counts', () => {
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: 'a'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  assert.throws(() => parseKnowledgePackJsonl('{bad json', manifest), /Dòng JSONL/);
  assert.throws(() => parseKnowledgePackJsonl('', manifest), /khai báo 1 bản ghi/);
  assert.throws(() => parseKnowledgePackJsonl('{}', { ...manifest, format: 'json' }), /JSONL/);
});

test('verifies checksum and installs a knowledge pack into IndexedDB', async () => {
  const contents = [
    JSON.stringify({
      id: 'greeting-1',
      title: 'Chào hỏi',
      content: 'Khi gặp người khác, có thể mở đầu bằng lời chào phù hợp.',
      status: 'published',
      trustLevel: 'curated',
      provenance: { type: 'authored', reference: 'Demi communication guide', license: 'CC-BY-4.0' },
    }),
  ].join('\n');
  const buffer = new TextEncoder().encode(contents);
  const checksum = await sha256Hex(buffer);
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    version: '2026.1',
    recordCount: 1,
    format: 'jsonl',
    sha256: checksum,
    locale: 'vi',
    categoryId: 'communication',
  };
  const file = {
    size: buffer.byteLength,
    arrayBuffer: async () => buffer.buffer,
    text: async () => contents,
  };

  const installed = await installKnowledgePack({ manifest, file });
  assert.equal(installed.written, 1);
  assert.equal(installed.packId, 'communication.vi');

  const results = await searchKnowledgeCandidates('Chào hỏi');
  assert.equal(results.some((record) => record.id === 'communication.vi:greeting-1'), true);
});

test('rejects a corrupted pack before replacing installed records', async () => {
  const contents = JSON.stringify({
    id: 'communication.vi:greeting-1',
    title: 'Chào hỏi',
    content: 'Nội dung đúng.',
  });
  const buffer = new TextEncoder().encode(contents);
  const manifest = {
    schemaVersion: 1,
    packId: 'communication.vi',
    recordCount: 1,
    format: 'jsonl',
    sha256: '0'.repeat(64),
    locale: 'vi',
    categoryId: 'communication',
  };
  const file = {
    size: buffer.byteLength,
    arrayBuffer: async () => buffer.buffer,
    text: async () => contents,
  };

  await assert.rejects(installKnowledgePack({ manifest, file }), /Checksum SHA-256/);
  assert.deepEqual(await searchKnowledgeCandidates('Chào hỏi'), []);
});
