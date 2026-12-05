export const PRETRAINED_EMBEDDING_DIMENSIONS = 384;
export const PRETRAINED_EMBEDDING_VERSION = 1;

function validateFloat32Embedding(vector) {
  if (!(vector instanceof Float32Array) || vector.length !== PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new TypeError('Vector pretrained không hợp lệ.');
  }
  let norm = 0;
  for (const value of vector) {
    if (!Number.isFinite(value)) {
      throw new TypeError('Vector pretrained chứa giá trị không hữu hạn.');
    }
    norm += value * value;
  }
  if (norm === 0) throw new RangeError('Vector pretrained không được rỗng.');
}

export function normalizeL2Vector(vector, emptyErrorMessage = '') {
  let norm = 0;
  for (const value of vector) norm += value * value;
  norm = Math.sqrt(norm);
  if (emptyErrorMessage && (!Number.isFinite(norm) || norm === 0)) {
    throw new Error(emptyErrorMessage);
  }
  if (norm > 0) {
    for (let index = 0; index < vector.length; index += 1) vector[index] /= norm;
  }
  return vector;
}

export function selectTopVectorKeys(vector, count) {
  return [...vector.keys()]
    .filter((index) => vector[index] !== 0)
    .sort((left, right) => Math.abs(vector[right]) - Math.abs(vector[left]) || left - right)
    .slice(0, count)
    .map((index) => index + ':' + (vector[index] < 0 ? '-' : '+'));
}

export function quantizePretrainedEmbedding(vector) {
  validateFloat32Embedding(vector);
  const quantized = new Int8Array(vector.length);
  for (let index = 0; index < vector.length; index += 1) {
    quantized[index] = Math.max(-127, Math.min(127, Math.round(vector[index] * 127)));
  }
  return quantized;
}

export function pretrainedEmbeddingKeys(vector, count = 8) {
  validateFloat32Embedding(vector);
  if (!Number.isInteger(count) || count < 1 || count > PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new RangeError('Số khóa embedding không hợp lệ.');
  }
  return selectTopVectorKeys(vector, count);
}

export function cosineQuantizedEmbedding(left, right) {
  if (!(left instanceof Int8Array) || !(right instanceof Float32Array) ||
    left.length !== PRETRAINED_EMBEDDING_DIMENSIONS || right.length !== left.length) {
    throw new TypeError('Không thể so sánh hai vector embedding khác kích thước.');
  }
  let score = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    const rightValue = right[index];
    if (!Number.isFinite(rightValue)) {
      throw new TypeError('Vector truy vấn chứa giá trị không hữu hạn.');
    }
    score += left[index] * rightValue;
    leftNorm += left[index] * left[index];
    rightNorm += rightValue * rightValue;
  }
  if (leftNorm === 0 || rightNorm === 0) {
    throw new RangeError('Không thể tính cosine với vector rỗng.');
  }
  return Math.max(-1, Math.min(1, score / Math.sqrt(leftNorm * rightNorm)));
}
