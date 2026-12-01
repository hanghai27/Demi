import test from 'node:test';
import assert from 'node:assert/strict';
import { embedTextOffline, cosineSimilarity, getOfflineVectorKeys } from './offlineEmbedding.js';

test('offline subword embedding is deterministic, normalized, and produces sparse index keys', () => {
  const left = embedTextOffline('Đội mũ bảo hiểm khi đi xe máy');
  const right = embedTextOffline('Đội mũ bảo hiểm khi đi xe máy');
  const different = embedTextOffline('Nấu ăn và làm bánh tại nhà');
  assert.equal(left.length, 128);
  assert.deepEqual([...left], [...right]);
  assert.ok(cosineSimilarity(left, right) > 0.999);
  assert.ok(cosineSimilarity(left, different) < 0.9);
  assert.ok(getOfflineVectorKeys('mũ bảo hiểm').length > 0);
});

test('offline embedding validates input and vector dimensions', () => {
  assert.throws(() => embedTextOffline(123), /phải là chuỗi/);
  assert.throws(() => embedTextOffline('test', 8), /Số chiều/);
  assert.throws(() => cosineSimilarity(new Float32Array(2), new Float32Array(3)), /cùng số chiều/);
});
