import {
  configureTransformersEnv,
  extractKeywords,
  normalizeSearchText,
  normalizeText,
} from './../../utils/textNormalization.ts';
export const OFFLINE_EMBEDDING_DIMENSIONS = 128;

interface WasmEmbeddingEngine {
  embedTextOffline: (input: string, dimensions: number) => Float32Array;
  cosineSimilarity?: (left: Float32Array, right: Float32Array) => number;
  selectTopVectorKeys?: (vector: Float32Array, count: number) => string;
  getOfflineVectorKeys?: (input: string, count: number) => string;
  quantizePretrainedEmbedding?: (vector: Float32Array) => Int8Array;
  pretrainedEmbeddingKeys?: (vector: Float32Array, count: number) => string;
  cosineQuantizedEmbedding?: (left: Int8Array, right: Float32Array) => number;
}

let wasmEmbeddingEngine: WasmEmbeddingEngine | null = null;

/**
 * Install the verified Rust/WASM offline-embedding engine. Passing null
 * restores the JavaScript implementation, which remains the safe fallback.
 * Pretrained model management stays in JavaScript/Transformers.js.
 */
export function installWasmEmbeddingEngine(engine: WasmEmbeddingEngine | null) {
  if (engine === null) {
    wasmEmbeddingEngine = null;
    return;
  }
  if (typeof engine.embedTextOffline !== 'function') {
    throw new TypeError('Demi WASM embedding engine không tương thích.');
  }
  wasmEmbeddingEngine = engine;
}

function warnEmbeddingFallback(error: unknown) {
  console.warn('Demi: Rust/WASM embedding thất bại; dùng bộ xử lý JavaScript an toàn.', error);
}

/** Runs a WASM engine call, warning and returning undefined on failure. */
function tryWasm<T>(invoke: () => T): T | undefined {
  try {
    return invoke();
  } catch (error) {
    warnEmbeddingFallback(error);
    return undefined;
  }
}

function hashFeature(value: string) {
  let hash = 2166136261;
  for (const character of value) {
    hash ^= character.codePointAt(0) ?? 0;
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/** Deterministic offline subword feature-hashing baseline; not a pretrained neural model. */
export function embedTextOffline(input: unknown, dimensions = OFFLINE_EMBEDDING_DIMENSIONS): Float32Array {
  if (typeof input !== 'string') throw new TypeError('Văn bản embedding phải là chuỗi.');
  if (!Number.isInteger(dimensions) || dimensions < 32 || dimensions > 4096) {
    throw new RangeError('Số chiều embedding phải từ 32 đến 4.096.');
  }
  const embedOffline = wasmEmbeddingEngine?.embedTextOffline;
  if (embedOffline) {
    const vector = tryWasm(() => embedOffline(input, dimensions));
    if (vector instanceof Float32Array && vector.length === dimensions) {
      return vector;
    }
  }

  const accentedText = normalizeText(input);
  const foldedText = normalizeSearchText(input);
  const accentedWords = extractKeywords(accentedText) as string[];
  const foldedWords = foldedText === accentedText ? [] : extractKeywords(foldedText) as string[];
  const uniqueWords = new Set([...accentedWords, ...foldedWords]);

  const features: Array<[string, number]> = [];
  for (const word of uniqueWords) {
    features.push(['w:' + word, 1]);
    const padded = ['^', ...Array.from(word), '$'];
    for (let size = 3; size <= 4; size += 1) {
      for (let index = 0; index <= padded.length - size; index += 1) {
        features.push(['c:' + padded.slice(index, index + size).join(''), 0.35]);
      }
    }
  }

  const seenBigrams = new Set<string>();
  for (const sequence of [accentedWords, foldedWords]) {
    for (let index = 0; index < sequence.length - 1; index += 1) {
      const bigramKey = 'b:' + sequence[index] + '_' + sequence[index + 1];
      if (seenBigrams.has(bigramKey)) continue;
      seenBigrams.add(bigramKey);
      features.push([bigramKey, 0.6]);
    }
  }

  const vector = new Float32Array(dimensions);
  for (const [feature, weight] of features) {
    const hash = hashFeature(feature);
    const slot = hash % dimensions;
    const sign = (hash & 0x80000000) === 0 ? 1 : -1;
    vector[slot] += sign * weight;
  }
  return normalizeL2Vector(vector);
}

export function cosineSimilarity(left: Float32Array, right: Float32Array): number {
  if (!(left instanceof Float32Array) || !(right instanceof Float32Array) ||
    left.length !== right.length) {
    throw new TypeError('Hai vector phải có cùng số chiều.');
  }
  if (left.length === 0) {
    throw new RangeError('Vector không được rỗng.');
  }
  let leftScale = 0;
  let rightScale = 0;
  for (let index = 0; index < left.length; index += 1) {
    const a = left[index];
    const b = right[index];
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      throw new TypeError('Vector chứa giá trị không hữu hạn.');
    }
    leftScale = Math.max(leftScale, Math.abs(a));
    rightScale = Math.max(rightScale, Math.abs(b));
  }
  if (leftScale === 0 || rightScale === 0) {
    throw new RangeError('Không thể tính cosine với vector rỗng.');
  }

  const cosine = wasmEmbeddingEngine?.cosineSimilarity;
  if (cosine) {
    const score = tryWasm(() => cosine(left, right));
    if (typeof score === 'number' && Number.isFinite(score)) {
      return Math.max(-1, Math.min(1, score));
    }
  }

  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    const a = left[index] / leftScale;
    const b = right[index] / rightScale;
    dot += a * b;
    leftNorm += a * a;
    rightNorm += b * b;
  }
  return Math.max(-1, Math.min(1, dot / Math.sqrt(leftNorm * rightNorm)));
}

export function getOfflineVectorKeys(input: unknown, count = 6, dimensions = OFFLINE_EMBEDDING_DIMENSIONS): string[] {
  const getKeys = wasmEmbeddingEngine?.getOfflineVectorKeys;
  if (dimensions === OFFLINE_EMBEDDING_DIMENSIONS && getKeys) {
    const keys = tryWasm(() => JSON.parse(getKeys(input as string, count)));
    if (Array.isArray(keys) && keys.every((key) => typeof key === 'string')) {
      return keys;
    }
  }
  return selectTopVectorKeys(embedTextOffline(input, dimensions), count);
}


// Shared vector math used by both offline and pretrained embedding paths.
export const PRETRAINED_EMBEDDING_DIMENSIONS = 384;
export const PRETRAINED_EMBEDDING_VERSION = 1;

function validateFloat32Embedding(vector: Float32Array) {
  if (!(vector instanceof Float32Array) || vector.length !== PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new TypeError('Vector pretrained không hợp lệ.');
  }
  let maxAbs = 0;
  for (const value of vector) {
    if (!Number.isFinite(value)) {
      throw new TypeError('Vector pretrained chứa giá trị không hữu hạn.');
    }
    const abs = Math.abs(value);
    if (abs > maxAbs) maxAbs = abs;
  }
  if (maxAbs === 0) {
    throw new RangeError('Vector pretrained không được rỗng.');
  }
  let scaledSumSquares = 0;
  for (const value of vector) {
    const scaled = value / maxAbs;
    scaledSumSquares += scaled * scaled;
  }
  const norm = maxAbs * Math.sqrt(scaledSumSquares);
  if (!Number.isFinite(norm)) {
    throw new TypeError('Vector pretrained chứa giá trị không hữu hạn.');
  }
  if (norm === 0) throw new RangeError('Vector pretrained không được rỗng.');
}

function normalizeL2Vector(vector: Float32Array, emptyErrorMessage = ''): Float32Array {
  let maxAbs = 0;
  for (const value of vector) {
    if (!Number.isFinite(value)) {
      throw new TypeError(emptyErrorMessage || 'Vector chứa giá trị không hữu hạn.');
    }
    maxAbs = Math.max(maxAbs, Math.abs(value));
  }
  if (maxAbs === 0) {
    if (emptyErrorMessage) throw new Error(emptyErrorMessage);
    return vector;
  }

  let scaledSumSquares = 0;
  for (const value of vector) {
    const scaled = value / maxAbs;
    scaledSumSquares += scaled * scaled;
  }
  const scaledNorm = Math.sqrt(scaledSumSquares);
  if (!Number.isFinite(scaledNorm) || scaledNorm === 0) {
    throw new Error(emptyErrorMessage || 'Không thể chuẩn hóa vector.');
  }
  for (let index = 0; index < vector.length; index += 1) {
    vector[index] = (vector[index] / maxAbs) / scaledNorm;
  }
  return vector;
}

interface TopKeyEntry {
  index: number;
  abs: number;
}

function isBetterTopKey(candidate: TopKeyEntry, current: TopKeyEntry) {
  return candidate.abs > current.abs ||
    (candidate.abs === current.abs && candidate.index < current.index);
}

export function selectTopVectorKeys(vector: ArrayLike<number> | null | undefined, count: number): string[] {
  const selectKeys = wasmEmbeddingEngine?.selectTopVectorKeys;
  if (selectKeys) {
    const keys = tryWasm(() => JSON.parse(selectKeys(vector as Float32Array, count)));
    if (Array.isArray(keys) && keys.every((key) => typeof key === 'string')) {
      return keys;
    }
  }
  if (!vector || typeof vector.length !== 'number') {
    throw new TypeError('Vector không hợp lệ.');
  }
  if (!Number.isInteger(count) || count < 1) {
    throw new RangeError('Số khóa embedding không hợp lệ.');
  }
  const limit = Math.min(count, vector.length);
  if (limit === 0) return [];

  const heap: TopKeyEntry[] = [];
  const siftUp = (startIndex: number) => {
    let index = startIndex;
    while (index > 0) {
      const parentIndex = (index - 1) >> 1;
      if (!isBetterTopKey(heap[parentIndex], heap[index])) break;
      const tmp = heap[parentIndex];
      heap[parentIndex] = heap[index];
      heap[index] = tmp;
      index = parentIndex;
    }
  };
  const siftDown = (startIndex: number) => {
    let index = startIndex;
    const length = heap.length;
    while (true) {
      const leftIndex = index * 2 + 1;
      if (leftIndex >= length) break;
      const rightIndex = leftIndex + 1;
      const worstChildIndex =
        rightIndex < length && isBetterTopKey(heap[leftIndex], heap[rightIndex])
          ? rightIndex
          : leftIndex;
      if (!isBetterTopKey(heap[index], heap[worstChildIndex])) break;
      const tmp = heap[index];
      heap[index] = heap[worstChildIndex];
      heap[worstChildIndex] = tmp;
      index = worstChildIndex;
    }
  };

  for (let index = 0; index < vector.length; index += 1) {
    const value = vector[index];
    if (value === 0) continue;
    const abs = Math.abs(value);
    const entry = { index, abs };
    if (heap.length < limit) {
      heap.push(entry);
      siftUp(heap.length - 1);
    } else if (isBetterTopKey(entry, heap[0])) {
      heap[0] = entry;
      siftDown(0);
    }
  }

  heap.sort((left, right) => right.abs - left.abs || left.index - right.index);
  return heap.map(({ index }) => index + ':' + (vector[index] < 0 ? '-' : '+'));
}

export function quantizePretrainedEmbedding(vector: Float32Array): Int8Array {
  const quantize = wasmEmbeddingEngine?.quantizePretrainedEmbedding;
  if (quantize) {
    const quantized = tryWasm(() => quantize(vector));
    if (quantized instanceof Int8Array && quantized.length === PRETRAINED_EMBEDDING_DIMENSIONS) {
      return quantized;
    }
  }
  validateFloat32Embedding(vector);
  const quantized = new Int8Array(vector.length);
  for (let index = 0; index < vector.length; index += 1) {
    quantized[index] = Math.max(-127, Math.min(127, Math.round(vector[index] * 127)));
  }
  return quantized;
}

export function pretrainedEmbeddingKeys(vector: Float32Array, count = 8): string[] {
  const getKeys = wasmEmbeddingEngine?.pretrainedEmbeddingKeys;
  if (getKeys) {
    const keys = tryWasm(() => JSON.parse(getKeys(vector, count)));
    if (Array.isArray(keys) && keys.every((key) => typeof key === 'string')) {
      return keys;
    }
  }
  validateFloat32Embedding(vector);
  if (!Number.isInteger(count) || count < 1 || count > PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new RangeError('Số khóa embedding không hợp lệ.');
  }
  return selectTopVectorKeys(vector, count);
}

/**
 * Tính cosine similarity giữa vector đã lượng tử hóa Int8 và vector truy vấn Float32.
 *
 * @param {Int8Array} left Vector đã lượng tử hóa (Int8Array, 384 chiều).
 * @param {Float32Array} right Vector truy vấn chuẩn hóa/chưa chuẩn hóa (Float32Array, 384 chiều).
 * @returns {number} Giá trị cosine trong khoảng [-1, 1].
 */
export function cosineQuantizedEmbedding(left: Int8Array, right: Float32Array): number {
  const cosineQuantized = wasmEmbeddingEngine?.cosineQuantizedEmbedding;
  if (cosineQuantized) {
    const score = tryWasm(() => cosineQuantized(left, right));
    if (score !== undefined) return score;
  }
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

// Local pretrained transformer embeddings; separate from the lexical feature-hashing baseline.
const PRETRAINED_EMBEDDING_MODEL =
  'onnx-community/granite-embedding-97m-multilingual-r2-ONNX';
const PRETRAINED_EMBEDDING_DTYPE = 'q8';

type TransformersModule = typeof import('@huggingface/transformers');
type ProgressCallback = (progress: unknown) => void;

interface PretrainedEmbeddingOutput {
  data: ArrayLike<number>;
  dims?: number[];
}

interface PretrainedEmbeddingExtractor {
  (texts: string[], options?: {
    pooling?: 'none' | 'mean' | 'cls' | 'first_token' | 'eos' | 'last_token';
    normalize?: boolean;
    truncation?: boolean;
    max_length?: number;
  }): Promise<PretrainedEmbeddingOutput>;
  dispose(): Promise<void>;
}

interface ExtractorOptions {
  allowDownload?: boolean;
  onProgress?: ProgressCallback;
}

let transformersPromise: Promise<TransformersModule> | null = null;
let extractorPromise: Promise<PretrainedEmbeddingExtractor | null> | null = null;
let cacheCheckPromise: Promise<boolean> | null = null;
let modelGeneration = 0;

async function getTransformers() {
  transformersPromise ??= import('@huggingface/transformers').then((transformers) =>
    configureTransformersEnv(transformers, {
      device: 'wasm',
      allowRemoteModels: true,
      allowLocalModels: false,
    })
  ).catch((error) => {
    transformersPromise = null;
    throw error;
  });
  return transformersPromise;
}

async function createExtractor({ onProgress }: { onProgress?: ProgressCallback } = {}): Promise<PretrainedEmbeddingExtractor> {
  const { pipeline } = await getTransformers();
  const extractor = await pipeline('feature-extraction', PRETRAINED_EMBEDDING_MODEL, {
    dtype: PRETRAINED_EMBEDDING_DTYPE,
    progress_callback: typeof onProgress === 'function' ? onProgress : undefined,
  });
  return extractor as unknown as PretrainedEmbeddingExtractor;
}

async function getExtractor({ allowDownload = false, onProgress }: ExtractorOptions = {}) {
  const generation = modelGeneration;
  const { ModelRegistry } = await getTransformers();
  if (generation !== modelGeneration) {
    return null;
  }

  if (!allowDownload && !extractorPromise) {
    const pendingCheck = (cacheCheckPromise ??= ModelRegistry.is_pipeline_cached(
      'feature-extraction',
      PRETRAINED_EMBEDDING_MODEL,
      { dtype: PRETRAINED_EMBEDDING_DTYPE }
    ).catch(() => {
      if (cacheCheckPromise === pendingCheck) {
        cacheCheckPromise = null;
      }
      return false;
    }));
    const isCached = await pendingCheck;
    if (generation !== modelGeneration || !isCached) {
      if (cacheCheckPromise === pendingCheck) {
        cacheCheckPromise = null;
      }
      return null;
    }
  }

  if (!extractorPromise) {
    cacheCheckPromise = null;
    const pendingExtractor = createExtractor({ onProgress }).then((extractor) => {
      if (generation !== modelGeneration) {
        if (typeof extractor?.dispose === 'function') {
          void extractor.dispose().catch(() => {});
        }
        return null;
      }
      return extractor;
    }).catch((error) => {
      if (extractorPromise === pendingExtractor) {
        extractorPromise = null;
      }
      cacheCheckPromise = null;
      throw error;
    });
    extractorPromise = pendingExtractor;
  }

  const extractor = await extractorPromise;
  if (generation !== modelGeneration) {
    return null;
  }
  return extractor;
}

export async function embedTextsPretrained(texts: unknown, { allowDownload = false, onProgress }: ExtractorOptions = {}) {
  if (!Array.isArray(texts) || texts.some((text) => typeof text !== 'string')) {
    throw new TypeError('Danh sách văn bản embedding không hợp lệ.');
  }
  const stringTexts = texts as string[];
  if (!stringTexts.length) return [];
  const extractor = await getExtractor({ allowDownload, onProgress });
  if (!extractor) return null;
  const output = await extractor(stringTexts, {
    pooling: 'cls',
    normalize: true,
    truncation: true,
    max_length: 512,
  });
  const data = output?.data;
  const dims = output?.dims;
  if (!data || !dims?.length) throw new Error('Không đọc được tensor embedding.');
  const dimension = dims[dims.length - 1];
  if (dimension !== PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new Error(`Kích thước embedding không đúng: ${dimension}.`);
  }
  if (dims.length >= 2 && dims[0] !== stringTexts.length) {
    throw new Error(`Số lượng vector embedding không khớp (${dims[0]}/${stringTexts.length}).`);
  }
  const rows = dims.length > 2 ? dims[dims.length - 2] : 1;
  const stride = dimension * rows;
  const requiredLength = (stringTexts.length - 1) * stride + dimension;
  if (!Number.isFinite(data.length) || data.length < requiredLength) {
    throw new Error('Dữ liệu tensor embedding bị thiếu hoặc không hợp lệ.');
  }
  return stringTexts.map((_, index) => {
    const offset = index * stride;
    const vector = new Float32Array(dimension);
    for (let item = 0; item < dimension; item += 1) {
      vector[item] = data[offset + item];
    }
    return normalizeL2Vector(
      vector,
      'Mô hình embedding trả về vector rỗng hoặc không hữu hạn.'
    );
  });
}

export async function installPretrainedEmbeddingModel(onProgress?: ProgressCallback) {
  const vectors = await embedTextsPretrained(
    ['Demi kiểm tra mô hình embedding tiếng Việt chạy ngoại tuyến.'],
    { allowDownload: true, onProgress }
  );
  if (!vectors?.[0]) throw new Error('Không thể khởi tạo mô hình embedding.');
  return {
    model: PRETRAINED_EMBEDDING_MODEL,
    dtype: PRETRAINED_EMBEDDING_DTYPE,
    dimensions: PRETRAINED_EMBEDDING_DIMENSIONS,
    ready: true,
  };
}

export async function removePretrainedEmbeddingModel() {
  modelGeneration += 1;
  const pendingExtractor = extractorPromise;
  extractorPromise = null;
  cacheCheckPromise = null;
  if (pendingExtractor) {
    void pendingExtractor.then((extractor) => {
      if (typeof extractor?.dispose === 'function') {
        return extractor.dispose();
      }
      return undefined;
    }).catch(() => {});
  }
  const { ModelRegistry } = await getTransformers();
  try {
    return await ModelRegistry.clear_pipeline_cache(
      'feature-extraction',
      PRETRAINED_EMBEDDING_MODEL,
      { dtype: PRETRAINED_EMBEDDING_DTYPE }
    );
  } finally {
    cacheCheckPromise = null;
  }
}
