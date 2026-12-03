import test from 'node:test';
import assert from 'node:assert/strict';
import {
  embedTextOffline,
  cosineSimilarity,
  getOfflineVectorKeys,
} from './offlineEmbedding.js';
import {
  PRETRAINED_EMBEDDING_DIMENSIONS,
  cosineQuantizedEmbedding,
  pretrainedEmbeddingKeys,
  quantizePretrainedEmbedding,
} from './pretrainedEmbedding.js';

test('offline embedding is deterministic and produces sparse index keys', () => {
  const left = embedTextOffline('Học một ngôn ngữ mới từng bước');
  const repeated = embedTextOffline('Học một ngôn ngữ mới từng bước');
  const different = embedTextOffline('Tính diện tích của hình tam giác');

  assert.equal(left.length, 128);
  assert.deepEqual([...left], [...repeated]);
  assert.ok(cosineSimilarity(left, repeated) > 0.999);
  assert.ok(cosineSimilarity(left, different) < 0.9);
  assert.ok(getOfflineVectorKeys('ngôn ngữ').length > 0);
});

test('offline embedding retains Unicode and supports Latin accent variants', () => {
  assert.ok(cosineSimilarity(
    embedTextOffline('Câu hỏi về ngôn ngữ'),
    embedTextOffline('Cau hoi ve ngon ngu')
  ) > 0.6);
  assert.ok(cosineSimilarity(
    embedTextOffline('中文学习'),
    embedTextOffline('中文学习')
  ) > 0.999);
});

test('offline embedding validates input and vector dimensions', () => {
  assert.throws(() => embedTextOffline(123), /phải là chuỗi/);
  assert.throws(() => embedTextOffline('test', 8), /Số chiều/);
  assert.throws(() => cosineSimilarity(new Float32Array(2), new Float32Array(3)), /cùng số chiều/);
});

test('quantizes pretrained vectors and computes cosine for scaled inputs', () => {
  const source = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  source[0] = 0.8;
  source[1] = 0.6;
  const quantized = quantizePretrainedEmbedding(source);
  const scaledQuery = Float32Array.from(source, (value) => value * 10);

  assert.ok(quantized instanceof Int8Array);
  assert.equal(quantized.length, PRETRAINED_EMBEDDING_DIMENSIONS);
  assert.ok(Math.abs(cosineQuantizedEmbedding(quantized, source) - 1) < 0.01);
  assert.ok(Math.abs(cosineQuantizedEmbedding(quantized, scaledQuery) - 1) < 0.01);
  assert.equal(pretrainedEmbeddingKeys(source).length, 2);
});

test('pretrained embedding rejects malformed and empty vectors', () => {
  const zero = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  const valid = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  valid[0] = 1;
  const nonFinite = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  nonFinite[0] = Number.NaN;

  assert.throws(() => quantizePretrainedEmbedding(new Float32Array(8)), /không hợp lệ/i);
  assert.throws(() => cosineQuantizedEmbedding(new Int8Array(8), new Float32Array(9)), /khác kích thước/i);
  assert.throws(() => quantizePretrainedEmbedding(zero), /không được rỗng/i);
  assert.throws(() => quantizePretrainedEmbedding(nonFinite), /không hữu hạn/i);
  assert.throws(() => pretrainedEmbeddingKeys(zero), /không được rỗng/i);
  assert.throws(() => pretrainedEmbeddingKeys(new Float32Array(8)), /không hợp lệ/i);
  assert.throws(() => pretrainedEmbeddingKeys(valid, 0), /Số khóa/i);
  assert.throws(() => cosineQuantizedEmbedding(
    new Int8Array(PRETRAINED_EMBEDDING_DIMENSIONS),
    new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS).fill(1)
  ), /vector rỗng/i);
});

test('pretrained cosine rejects non-finite query vectors', () => {
  const source = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  source[0] = 1;
  const quantized = quantizePretrainedEmbedding(source);
  const query = Float32Array.from(source);
  query[1] = Number.POSITIVE_INFINITY;

  assert.throws(() => cosineQuantizedEmbedding(quantized, query), /không hữu hạn/i);
});
