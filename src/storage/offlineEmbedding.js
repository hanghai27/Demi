import { normalizeVietnamese } from '../utils/chatbotEngine.js';

export const OFFLINE_EMBEDDING_VERSION = 1;
export const OFFLINE_EMBEDDING_DIMENSIONS = 256;

function hashFeature(value) {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/** Deterministic offline subword feature-hashing baseline; not a pretrained neural model. */
export function embedTextOffline(input, dimensions = OFFLINE_EMBEDDING_DIMENSIONS) {
  if (typeof input !== 'string') throw new TypeError('Văn bản embedding phải là chuỗi.');
  if (!Number.isInteger(dimensions) || dimensions < 32 || dimensions > 4096) {
    throw new RangeError('Số chiều embedding phải từ 32 đến 4.096.');
  }
  const text = normalizeVietnamese(input).replace(/[^a-z0-9 ]/g, ' ').replace(/\\s+/g, ' ').trim();
  const features = [];
  const words = text.split(' ').filter(Boolean);
  for (const word of words) {
    features.push(['w:' + word, 1]);
    const padded = '^' + word + '$';
    for (let size = 3; size <= 4; size += 1) {
      for (let index = 0; index <= padded.length - size; index += 1) {
        features.push(['c:' + padded.slice(index, index + size), 0.35]);
      }
    }
  }
  for (let index = 0; index < words.length - 1; index += 1) {
    features.push(['b:' + words[index] + '_' + words[index + 1], 0.6]);
  }
  const vector = new Float32Array(dimensions);
  for (const [feature, weight] of features) {
    const hash = hashFeature(feature);
    const slot = hash % dimensions;
    const sign = (hash & 0x80000000) === 0 ? 1 : -1;
    vector[slot] += sign * weight;
  }
  let norm = 0;
  for (const value of vector) norm += value * value;
  norm = Math.sqrt(norm);
  if (norm > 0) for (let index = 0; index < vector.length; index += 1) vector[index] /= norm;
  return vector;
}

export function cosineSimilarity(left, right) {
  if (!left || !right || left.length !== right.length) throw new TypeError('Hai vector phải có cùng số chiều.');
  let score = 0;
  for (let index = 0; index < left.length; index += 1) score += left[index] * right[index];
  return Math.max(-1, Math.min(1, score));
}

export function getOfflineVectorKeys(input, count = 12) {
  const vector = embedTextOffline(input);
  return [...vector.keys()]
    .sort((left, right) => Math.abs(vector[right]) - Math.abs(vector[left]) || left - right)
    .slice(0, count)
    .filter((index) => vector[index] !== 0)
    .map((index) => index + ':' + (vector[index] < 0 ? '-' : '+'));
}
