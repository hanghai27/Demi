let transformersPromise = null;

async function getTransformers() {
  transformersPromise ??= import('@huggingface/transformers').then((transformers) => {
    transformers.env.useBrowserCache = true;
    transformers.env.useWasmCache = true;
    transformers.env.allowRemoteModels = true;
    transformers.env.allowLocalModels = false;
    return transformers;
  }).catch((error) => {
    transformersPromise = null;
    throw error;
  });
  return transformersPromise;
}

const PRETRAINED_EMBEDDING_MODEL =
  'onnx-community/granite-embedding-97m-multilingual-r2-ONNX';
const PRETRAINED_EMBEDDING_DTYPE = 'q8';
export const PRETRAINED_EMBEDDING_DIMENSIONS = 384;
export const PRETRAINED_EMBEDDING_VERSION = 1;

let extractorPromise = null;
let cacheCheckPromise = null;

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

async function createExtractor({ onProgress } = {}) {
  const { pipeline } = await getTransformers();
  return pipeline('feature-extraction', PRETRAINED_EMBEDDING_MODEL, {
    dtype: PRETRAINED_EMBEDDING_DTYPE,
    progress_callback: typeof onProgress === 'function' ? onProgress : undefined,
  });
}

async function getExtractor({ allowDownload = false, onProgress } = {}) {
  const { ModelRegistry } = await getTransformers();
  if (!allowDownload && !extractorPromise) {
    cacheCheckPromise ??= ModelRegistry.is_pipeline_cached(
      'feature-extraction',
      PRETRAINED_EMBEDDING_MODEL,
      { dtype: PRETRAINED_EMBEDDING_DTYPE }
    ).catch(() => false);
    if (!(await cacheCheckPromise)) return null;
  }
  if (!extractorPromise) {
    extractorPromise = createExtractor({ onProgress }).catch((error) => {
      extractorPromise = null;
      throw error;
    });
  }
  return extractorPromise;
}

export async function embedTextsPretrained(texts, { allowDownload = false, onProgress } = {}) {
  if (!Array.isArray(texts) || texts.some((text) => typeof text !== 'string')) {
    throw new TypeError('Danh sách văn bản embedding không hợp lệ.');
  }
  if (!texts.length) return [];
  const extractor = await getExtractor({ allowDownload, onProgress });
  if (!extractor) return null;
  const output = await extractor(texts, {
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
  const rows = dims.length > 2 ? dims[dims.length - 2] : 1;
  const stride = dimension * rows;
  return texts.map((_, index) => {
    const vector = new Float32Array(dimension);
    for (let item = 0; item < dimension; item += 1) {
      vector[item] = data[index * stride + item];
    }
    let norm = 0;
    for (const value of vector) norm += value * value;
    norm = Math.sqrt(norm);
    if (!Number.isFinite(norm) || norm === 0) {
      throw new Error('Mô hình embedding trả về vector rỗng hoặc không hữu hạn.');
    }
    for (let item = 0; item < dimension; item += 1) vector[item] /= norm;
    return vector;
  });
}

export async function installPretrainedEmbeddingModel(onProgress) {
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
  const { ModelRegistry } = await getTransformers();
  extractorPromise = null;
  cacheCheckPromise = Promise.resolve(false);
  return ModelRegistry.clear_pipeline_cache(
    'feature-extraction',
    PRETRAINED_EMBEDDING_MODEL,
    { dtype: PRETRAINED_EMBEDDING_DTYPE }
  );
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

  return [...vector.keys()]
    .filter((index) => vector[index] !== 0)
    .sort((left, right) => Math.abs(vector[right]) - Math.abs(vector[left]) || left - right)
    .slice(0, count)
    .map((index) => index + ':' + (vector[index] < 0 ? '-' : '+'));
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
