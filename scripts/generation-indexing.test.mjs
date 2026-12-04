import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildGenerationIndexRows,
  getGenerationRecordIndexPrefix,
  GENERATION_INDEX_STORES,
} from '../src/infrastructure/database/generationIndexing.js';

test('builds unique deterministic postings for every generation index', () => {
  const rows = buildGenerationIndexRows({
    id: 'item:1',
    source: 'learned',
    tokens: ['hello', 'hello', 'world'],
    normalizedAliases: ['xin chao', 'xin chao'],
    vectorKeys: ['v:1', 'v:2'],
    pretrainedVectorKeys: ['p/1'],
  }, { generationId: 'generation-A' });

  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens].map((row) => row.key), [
    ['generation-A', 'hello', 'learned', 'item:1'],
    ['generation-A', 'world', 'learned', 'item:1'],
  ]);
  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens][0].recordKey,
    ['generation-A', 'learned', 'item:1']);
  assert.equal(rows[GENERATION_INDEX_STORES.aliases].length, 1);
  assert.equal(rows[GENERATION_INDEX_STORES.vectorKeys].length, 2);
  assert.equal(rows[GENERATION_INDEX_STORES.pretrainedVectorKeys].length, 1);
});

test('keeps arbitrary Unicode and delimiters as distinct compound key parts', () => {
  const rows = buildGenerationIndexRows({
    id: 'id|with|pipes',
    source: 'custom',
    tokens: ['dấu|gạch', 'emoji-😀', '日本語'],
  }, { generationId: 'gen|一' });

  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens].map((row) => row.key), [
    ['gen|一', 'dấu|gạch', 'custom', 'id|with|pipes'],
    ['gen|一', 'emoji-😀', 'custom', 'id|with|pipes'],
    ['gen|一', '日本語', 'custom', 'id|with|pipes'],
  ]);
});

test('isolates identical postings across generations', () => {
  const record = { id: 'same', source: 'learned', tokens: ['shared'] };
  const first = buildGenerationIndexRows(record, { generationId: 'g1' });
  const second = buildGenerationIndexRows(record, { generationId: 'g2' });

  assert.notDeepEqual(
    first[GENERATION_INDEX_STORES.tokens][0].key,
    second[GENERATION_INDEX_STORES.tokens][0].key
  );
  assert.equal(first[GENERATION_INDEX_STORES.tokens][0].value,
    second[GENERATION_INDEX_STORES.tokens][0].value);
});

test('ignores malformed optional index arrays but rejects invalid identity', () => {
  const rows = buildGenerationIndexRows({
    id: 'record',
    source: 'learned',
    tokens: 'not-an-array',
  }, { generationId: 'g1' });

  assert.deepEqual(rows[GENERATION_INDEX_STORES.tokens], []);
  assert.throws(() => buildGenerationIndexRows({}, { generationId: 'g1' }), /record.source/);
  assert.throws(() => buildGenerationIndexRows({
    id: 'record', source: 'learned',
  }), /generationId/);
});

test('returns the compound-key prefix for record-scoped cleanup', () => {
  assert.deepEqual(getGenerationRecordIndexPrefix({
    generationId: 'g1',
    source: 'pack',
    recordId: 'pack:record',
  }), ['g1', '', 'pack', 'pack:record']);
});
