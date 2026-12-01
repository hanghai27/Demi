import { pipeline, env, ModelRegistry } from '@huggingface/transformers';

export const PRETRAINED_EMBEDDING_MODEL =
  'onnx-community/granite-embedding-97m-multilingual-r2-ONNX';
export const PRETRAINED_EMBEDDING_DTYPE = 'q8';
export const PRETRAINED_EMBEDDING_DIMENSIONS = 384;
export const PRETRAINED_EMBEDDING_VERSION = 1;

let extractorPromise = null;
let cacheCheckPromise = null;

function configureBrowserCache() {
  env.useBrowserCache = true;
  env.useWasmCache = true;
  env.allowRemoteModels = true;
}

async function createExtractor({ allowDownload = false, onProgress } = {}) {
  configureBrowserCache();
  return pipeline('feature-extraction', PRETRAINED_EMBEDDING_MODEL, {
    dtype: PRETRAINED_EMBEDDING_DTYPE,
    ...(allowDownload ? {} : { local_files_only: true }),
    progress_callback: typeof onProgress === 'function' ? onProgress : undefined,
  });
}

async function getExtractor({ allowDownload = false, onProgress } = {}) {
  if (!allowDownload && !extractorPromise) {
    cacheCheckPromise ??= ModelRegistry.is_pipeline_cached(
      'feature-extraction',
      PRETRAINED_EMBEDDING_MODEL,
      { dtype: PRETRAINED_EMBEDDING_DTYPE }
    ).catch(() => false);
    if (!(await cacheCheckPromise)) return null;
  }
  if (!extractorPromise) {
    extractorPromise = createExtractor({ allowDownload, onProgress }).catch((error) => {
      extractorPromise = null;
      throw error;
    });
  }
  return extractorPromise;
}

function normalizeOutput(output) {
  const data = output?.data;
  const dims = output?.dims;
  if (!data || !dims?.length) {
    throw new Error('Mô hình embedding trả về tensor không hợp lệ.');
  }
  const dimension = dims[dims.length - 1];
  if (dimension !== PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new Error(`Kích thước embedding không đúng: ${dimension}.`);
  }
  // Granite uses CLS pooling for sentence embeddings.
  const vector = new Float32Array(dimension);
  for (let index = 0; index < dimension; index += 1) vector[index] = data[index];
  let norm = 0;
  for (const value of vector) norm += value * value;
  norm = Math.sqrt(norm);
  if (!Number.isFinite(norm) || norm === 0) {
    throw new Error('Mô hình embedding trả về vector rỗng hoặc không hữu hạn.');
  }
  for (let index = 0; index < vector.length; index += 1) vector[index] /= norm;
  return vector;
}

export async function embedTextsPretrained(texts, { allowDownload = false, onProgress } = {}) {
  if (!Array.isArray(texts) || texts.some((text) => typeof text !== 'string')) {
    throw new TypeError('Danh sách văn bản embedding không hợp lệ.');
  }
  if (!texts.length) return [];
  const extractor = await getExtractor({ allowDownload, onProgress });
  if (!extractor) return null;
  const output = await extractor(texts, { pooling: 'cls', normalize: true });
  const data = output?.data;
  const dims = output?.dims;
  if (!data || !dims?.length) throw new Error('Không đọc được tensor embedding.');
  const dimension = dims[dims.length - 1];
  if (dimension !== PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new Error(`Kích thước embedding không đúng: ${dimension}.`);
  }
  const rows = dims.length > 2 ? dims[dims.length - 2] : 1;
  const stride = dimension * rows;
  if (texts.length > 1 && rows !== 1) {
    throw new Error('Mô hình không trả về một vector CLS cho mỗi văn bản.');
  }
  return texts.map((_, index) => normalizeOutput({
    data: data.subarray(index * stride, index * stride + dimension),
    dims: [1, dimension],
  }));
}

export async function installPretrainedEmbeddingModel(onProgress) {
  extractorPromise = null;
  cacheCheckPromise = Promise.resolve(false);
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

export function quantizePretrainedEmbedding(vector) {
  if (!(vector instanceof Float32Array) || vector.length !== PRETRAINED_EMBEDDING_DIMENSIONS) {
    throw new TypeError('Vector pretrained không hợp lệ.');
  }
  const quantized = new Int8Array(vector.length);
  for (let index = 0; index < vector.length; index += 1) {
    quantized[index] = Math.max(-127, Math.min(127, Math.round(vector[index] * 127)));
  }
  return quantized;
}

export function pretrainedEmbeddingKeys(vector, count = 8) {
  if (!(vector instanceof Float32Array) || vector.length !== PRETRAINED_EMBEDDING_DIMENSIONS) return [];
  return [...vector.keys()]
    .sort((left, right) => Math.abs(vector[right]) - Math.abs(vector[left]) || left - right)
    .slice(0, count)
    .map((index) => index + ':' + (vector[index] < 0 ? '-' : '+'));
}

export function cosineQuantizedEmbedding(left, right) {
  if (!(left instanceof Int8Array) || !(right instanceof Float32Array) || left.length !== right.length) {
    throw new TypeError('Không thể so sánh hai vector embedding khác kích thước.');
  }
  let score = 0;
  for (let index = 0; index < left.length; index += 1) score += (left[index] / 127) * right[index];
  return Math.max(-1, Math.min(1, score));
}
