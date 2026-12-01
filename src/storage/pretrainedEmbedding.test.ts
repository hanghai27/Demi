import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PRETRAINED_EMBEDDING_DIMENSIONS,
  cosineQuantizedEmbedding,
  pretrainedEmbeddingKeys,
  quantizePretrainedEmbedding,
} from './pretrainedEmbedding.js';

test('quantizes pretrained vectors and preserves cosine direction', () => {
  const source = new Float32Array(PRETRAINED_EMBEDDING_DIMENSIONS);
  source[0] = 0.8;
  source[1] = 0.6;
  const quantized = quantizePretrainedEmbedding(source);
  assert.ok(quantized instanceof Int8Array);
  assert.equal(quantized.length, PRETRAINED_EMBEDDING_DIMENSIONS);
  assert.ok(Math.abs(cosineQuantizedEmbedding(quantized, source) - 1) < 0.01);
  assert.equal(pretrainedEmbeddingKeys(source).length, 8);
});

test('rejects malformed pretrained vectors', () => {
  assert.throws(() => quantizePretrainedEmbedding(new Float32Array(8)), /không hợp lệ/i);
  assert.throws(() => cosineQuantizedEmbedding(new Int8Array(8), new Float32Array(8)), /khác kích thước/i);
});
