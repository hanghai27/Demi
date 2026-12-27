export type UnknownRecord = Record<string, unknown>;
export type ProgressCallback = (progress: unknown) => void;
export type TransformersModule = typeof import('@huggingface/transformers');

export function asUnknownRecord(value: unknown): UnknownRecord | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : null;
}

interface WasmTextNormalizer {
  normalizeText: (value: string) => string;
  normalizeSearchText: (value: string) => string;
  rankLexicalCandidates?: (recordsJson: string, queryTokensJson: string, normalizedQuery: string, source: string | null, maxCandidates: number) => string;
  extractKeywords?: (value: string) => string[];
  normalizeRecordKeywords?: (keywordSourcesJson: string, fallbackText: string, maxItems: number, maxLength: number, truncateLong: boolean) => string;
  areQuestionsEquivalent?: (left: string | null, right: string | null) => boolean;
  computeTextDiff?: (beforeText: string, afterText: string) => string;
}

let wasmTextNormalizer: WasmTextNormalizer | null = null;

/**
 * Install the verified Rust/WASM text normalizers. Passing null restores the
 * legacy JavaScript implementation, which remains the safe fallback.
 */
export function installWasmTextNormalizer(normalizer: WasmTextNormalizer | null) {
  if (normalizer === null) {
    wasmTextNormalizer = null;
    return;
  }
  if (
    typeof normalizer.normalizeText !== 'function' ||
    typeof normalizer.normalizeSearchText !== 'function'
  ) {
    throw new TypeError('Demi WASM normalizer không tương thích.');
  }
  wasmTextNormalizer = normalizer;
}

export function tryWasmWithFallback<T>(scope: string, invoke: () => T): T | undefined {
  try {
    return invoke();
  } catch (error) {
    console.warn(`Demi: Rust/WASM ${scope} thất bại; dùng bộ xử lý JavaScript an toàn.`, error);
    return undefined;
  }
}

function normalizeTextFallback(text: string): string {
  return text
    .normalize('NFC')
    .toLowerCase()
    .replace(/[\p{P}\p{S}]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeSearchTextFallback(text: string): string {
  return normalizeTextFallback(text)
    .normalize('NFD')
    .replace(/(\p{Script=Latin})\p{M}+/gu, '$1')
    .normalize('NFC');
}

export function normalizeText(text: unknown): string {
  if (typeof text !== 'string') return '';
  if (wasmTextNormalizer) {
    const normalized = tryWasmWithFallback('normalizeText', () => {
      const value = wasmTextNormalizer!.normalizeText(text);
      if (typeof value === 'string') return value;
      throw new TypeError('WASM normalizeText phải trả về chuỗi.');
    });
    if (normalized !== undefined) return normalized;
  }
  return normalizeTextFallback(text);
}

export function normalizeSearchText(text: unknown): string {
  if (typeof text !== 'string') return '';
  if (wasmTextNormalizer) {
    const normalized = tryWasmWithFallback('normalizeSearchText', () => {
      const value = wasmTextNormalizer!.normalizeSearchText(text);
      if (typeof value === 'string') return value;
      throw new TypeError('WASM normalizeSearchText phải trả về chuỗi.');
    });
    if (normalized !== undefined) return normalized;
  }
  return normalizeSearchTextFallback(text);
}

export function extractKeywords(text: unknown): string[] {
  if (wasmTextNormalizer?.extractKeywords) {
    const keywords = tryWasmWithFallback('extractKeywords', () => {
      const parsed = wasmTextNormalizer!.extractKeywords!(text as string);
      if (Array.isArray(parsed) && parsed.every((item) => typeof item === 'string')) {
        return [...new Set(parsed)];
      }
      return undefined;
    });
    if (keywords !== undefined) return keywords;
  }
  const value = normalizeText(text);
  if (!value) return [];
  return [...new Set(value.match(/[\p{L}\p{M}\p{N}]+/gu) || [])];
}

export function uniqueTrimmedStrings(values: unknown, maxItems = Infinity): string[] {
  if (!Array.isArray(values)) return [];
  const result: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    if (typeof value !== 'string') continue;
    const trimmed = value.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    result.push(trimmed);
    if (result.length >= maxItems) break;
  }
  return result;
}

/**
 * @param {unknown} keywordSources
 * @param {{ fallbackText?: string, maxItems?: number, maxLength?: number, truncateLong?: boolean }} [options]
 */
export function normalizeRecordKeywords(
  keywordSources: unknown[] = [],
  {
    fallbackText = '',
    maxItems = KNOWLEDGE_RECORD_LIMITS.maxKeywordsPerEntry,
    maxLength = KNOWLEDGE_RECORD_LIMITS.maxKeywordLength,
    truncateLong = false,
  } = {},
) {
  if (wasmTextNormalizer?.normalizeRecordKeywords && Array.isArray(keywordSources)) {
    const parsed = tryWasmWithFallback('normalizeRecordKeywords', () => {
      const keywords = JSON.parse(wasmTextNormalizer!.normalizeRecordKeywords!(
        JSON.stringify(keywordSources),
        typeof fallbackText === 'string' ? fallbackText : '',
        maxItems,
        maxLength,
        Boolean(truncateLong),
      )) as unknown;
      if (Array.isArray(keywords) && keywords.every((item) => typeof item === 'string')) {
        return [...new Set(keywords as string[])];
      }
      return undefined;
    });
    if (parsed !== undefined) return parsed;
  }
  const result: string[] = [];
  const seenLower = new Set<string>();
  const tryAdd = (rawValue: unknown) => {
    if (result.length >= maxItems || typeof rawValue !== 'string') return;
    let trimmed = rawValue.trim();
    if (!trimmed) return;
    if (trimmed.length > maxLength) {
      if (!truncateLong) return;
      trimmed = sliceTextHeadSafe(trimmed, maxLength).trim();
      if (!trimmed) return;
    }
    const dedupeKey = trimmed.normalize('NFC').toLowerCase();
    if (seenLower.has(dedupeKey)) return;
    seenLower.add(dedupeKey);
    result.push(trimmed);
  };

  if (Array.isArray(keywordSources)) {
    for (const item of keywordSources) {
      tryAdd(item);
      if (result.length >= maxItems) break;
    }
  }

  if (result.length === 0 && typeof fallbackText === 'string' && fallbackText.trim()) {
    for (const token of extractKeywords(fallbackText)) {
      tryAdd(token);
      if (result.length >= maxItems) break;
    }
    if (result.length === 0) {
      const bounded = sliceTextHeadSafe(fallbackText.trim(), maxLength).trim();
      tryAdd(bounded);
    }
  }

  return result;
}

export function areQuestionsEquivalent(left: unknown, right: unknown) {
  const wasmCompatible = (value: unknown) => value == null || typeof value === 'string';
  if (
    wasmTextNormalizer?.areQuestionsEquivalent &&
    wasmCompatible(left) && wasmCompatible(right)
  ) {
    const eq = tryWasmWithFallback('areQuestionsEquivalent', () =>
      wasmTextNormalizer!.areQuestionsEquivalent!(
        typeof left === 'string' ? left : null,
        typeof right === 'string' ? right : null,
      ) === true
    );
    if (eq !== undefined) return eq;
  }
  const normLeft = normalizeText(left);
  const normRight = normalizeText(right);
  if (normLeft || normRight) return normLeft === normRight;
  return String(left ?? '').trim() === String(right ?? '').trim();
}

export function getRecordDisplayQuestion(record: UnknownRecord | null | undefined): string {
  if (!record || typeof record !== 'object') return '';
  const keywords = Array.isArray(record.keywords)
    ? record.keywords
        .filter((word): word is string => typeof word === 'string' && Boolean(word.trim()))
        .map((word) => word.trim())
    : [];
  const rawQuestion = typeof record.question === 'string' ? record.question.trim() : '';
  if (rawQuestion) {
    // Heal records whose stored question was previously synthesized by joining all keywords.
    if (keywords.length > 1 && rawQuestion === keywords.join(' ')) {
      return keywords[0];
    }
    return rawQuestion;
  }
  const rawTitle = typeof record.title === 'string' ? record.title.trim() : '';
  if (rawTitle) return rawTitle;
  return keywords[0] || '';
}

export function sliceTextHeadSafe(text: unknown, maxLength: number): string {
  if (typeof text !== 'string' || maxLength <= 0) return '';
  if (text.length <= maxLength) {
    return typeof text.toWellFormed === 'function' ? text.toWellFormed() : text;
  }
  let sliced = text.slice(0, maxLength);
  if (sliced.length > 0) {
    const lastCode = sliced.charCodeAt(sliced.length - 1);
    if (lastCode >= 0xd800 && lastCode <= 0xdbff) {
      sliced = sliced.slice(0, -1);
    }
  }
  return typeof sliced.toWellFormed === 'function' ? sliced.toWellFormed() : sliced;
}

export function sliceTextTailSafe(text: unknown, maxLength: number): string {
  if (typeof text !== 'string' || maxLength <= 0) return '';
  if (text.length <= maxLength) {
    return typeof text.toWellFormed === 'function' ? text.toWellFormed() : text;
  }
  let sliced = text.slice(-maxLength);
  if (sliced.length > 0) {
    const firstCode = sliced.charCodeAt(0);
    if (firstCode >= 0xdc00 && firstCode <= 0xdfff) {
      sliced = sliced.slice(1);
    }
  }
  return typeof sliced.toWellFormed === 'function' ? sliced.toWellFormed() : sliced;
}

export function getSurrogateSafeSliceIndex(text: unknown, index: number): number {
  if (typeof text !== 'string' || index <= 0) return 0;
  if (index >= text.length) return text.length;
  const prevCode = text.charCodeAt(index - 1);
  if (prevCode >= 0xd800 && prevCode <= 0xdbff) {
    return index + 1;
  }
  return index;
}

export function createKnowledgeSignature(data: unknown): string {
  // Hash the complete JSON-shaped value incrementally: sampling can miss edits
  // outside the sample, while JSON.stringify on a million-record pack creates
  // a second, very large string in memory. This is change detection, not crypto.
  let hashA = 0x811c9dc5;
  let hashB = 0x9e3779b9;
  let hashC = 0x85ebca6b;
  let hashD = 0xc2b2ae35;
  let length = 0;

  const write = (chunk: string) => {
    for (let index = 0; index < chunk.length; index += 1) {
      const code = chunk.charCodeAt(index);
      hashA = Math.imul(hashA ^ code, 0x01000193);
      hashB = Math.imul(hashB ^ (code + length), 0x27d4eb2d);
      hashC = Math.imul(hashC ^ (code ^ length), 0x165667b1);
      hashD = Math.imul(hashD ^ (code + (length >>> 1)), 0x85ebca6b);
      length += 1;
    }
  };

  const active = new WeakSet<object>();
  const visit = (value: unknown, inArray = false): boolean => {
    if (value === null) {
      write('null');
      return true;
    }
    if (typeof value === 'string') {
      write(JSON.stringify(value));
      return true;
    }
    if (typeof value === 'number') {
      write(Number.isFinite(value) ? String(value) : 'null');
      return true;
    }
    if (typeof value === 'boolean') {
      write(value ? 'true' : 'false');
      return true;
    }
    if (typeof value === 'undefined' || typeof value === 'function' || typeof value === 'symbol') {
      if (inArray) write('null');
      return inArray;
    }
    if (typeof value === 'bigint') {
      throw new TypeError('Knowledge signature không hỗ trợ BigInt.');
    }

    const objectValue = value as object;
    if (active.has(objectValue)) {
      throw new TypeError('Knowledge signature không hỗ trợ tham chiếu vòng.');
    }
    active.add(objectValue);
    try {
      if (Array.isArray(value)) {
        write('[');
        for (let index = 0; index < value.length; index += 1) {
          if (index > 0) write(',');
          if (!(index in value)) write('null');
          else visit(value[index], true);
        }
        write(']');
        return true;
      }

      const record = value as Record<string, unknown>;
      const keys = Object.keys(record).sort().filter((key) => {
        const item = record[key];
        return typeof item !== 'undefined' &&
          typeof item !== 'function' &&
          typeof item !== 'symbol';
      });
      write('{');
      keys.forEach((key, index) => {
        if (index > 0) write(',');
        write(JSON.stringify(key));
        write(':');
        visit(record[key]);
      });
      write('}');
      return true;
    } finally {
      active.delete(objectValue);
    }
  };

  visit(data, true);
  return [hashA, hashB, hashC, hashD]
    .map((value) => (value >>> 0).toString(16).padStart(8, '0'))
    .join('') + ':' + length.toString(36);
}

export function canonicalizeValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonicalizeValue);
  const record = asUnknownRecord(value);
  if (!record) return value;
  return Object.fromEntries(
    Object.keys(record)
      .filter((key) => key !== '__proto__')
      .sort()
      .map((key) => [key, canonicalizeValue(record[key])])
  );
}

export function formatErrorMessage(error: unknown, fallback = 'Lỗi không xác định.'): string {
  return error instanceof Error ? error.message : fallback;
}

export function formatLocaleCount(value: unknown, locale = 'vi-VN'): string {
  const numeric = Number(value);
  return (Number.isFinite(numeric) ? numeric : 0).toLocaleString(locale);
}

export function createAbortError(message = 'Thao tác đã bị hủy.'): Error {
  const error = new Error(message);
  error.name = 'AbortError';
  return error;
}

export function createUniqueId(prefix = '', separator = '-'): string {
  const random = globalThis.crypto?.randomUUID?.() ||
    `${Date.now().toString(36)}${separator}${Math.random().toString(36).slice(2, 10)}`;
  return prefix ? `${prefix}${separator}${random}` : random;
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** Synchronous FIPS 180-4 SHA-256 hex digest for isomorphic TS modules. */
export function sha256HexSync(input: string | Uint8Array): string {
  const bytes = typeof input === 'string' ? new TextEncoder().encode(input) : input;
  const bitLen = bytes.length * 8;
  const paddedLength = Math.ceil((bytes.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLength);
  padded.set(bytes);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLength - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLength - 4, bitLen >>> 0, false);

  const hash = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  const w = new Uint32Array(64);
  const rotr = (value: number, bits: number) => (value >>> bits) | (value << (32 - bits));

  for (let offset = 0; offset < paddedLength; offset += 64) {
    for (let i = 0; i < 16; i += 1) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i += 1) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = hash;
    for (let i = 0; i < 64; i += 1) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    hash[0] = (hash[0] + a) >>> 0;
    hash[1] = (hash[1] + b) >>> 0;
    hash[2] = (hash[2] + c) >>> 0;
    hash[3] = (hash[3] + d) >>> 0;
    hash[4] = (hash[4] + e) >>> 0;
    hash[5] = (hash[5] + f) >>> 0;
    hash[6] = (hash[6] + g) >>> 0;
    hash[7] = (hash[7] + h) >>> 0;
  }

  return Array.from(hash, (word) => word.toString(16).padStart(8, '0')).join('');
}

export async function sha256Hex(
  input: string | ArrayBuffer | ArrayBufferView,
  unsupportedMessage = 'Trình duyệt không hỗ trợ Web Crypto API để xác minh checksum SHA-256.',
): Promise<string> {
  if (!globalThis.crypto?.subtle) {
    throw new Error(unsupportedMessage);
  }
  const data = (typeof input === 'string' ? new TextEncoder().encode(input) : input) as BufferSource;
  const digest = await globalThis.crypto.subtle.digest('SHA-256', data);
  return [...new Uint8Array(digest)]
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

export function yieldToMainThread(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export const KNOWLEDGE_SOURCES = Object.freeze(['bundled', 'custom', 'learned', 'pack'] as const);
export type KnowledgeSource = (typeof KNOWLEDGE_SOURCES)[number];
const KNOWLEDGE_VERSION_STATUSES = Object.freeze(['active', 'superseded']);
const KNOWLEDGE_REVIEW_STATUSES = Object.freeze(['pending_review', 'accepted', 'rejected', 'stale']);

export const MAX_KNOWLEDGE_BATCH_SIZE = 100_000;

export const KNOWLEDGE_RECORD_LIMITS = Object.freeze({
  maxEntries: 1000000,
  maxKeywordsPerEntry: 30,
  maxKeywordLength: 120,
  maxQuestionLength: 500,
  maxAnswerLength: 10000,
});

function isValidKnowledgeSource(source: unknown): source is KnowledgeSource {
  return typeof source === 'string' && (KNOWLEDGE_SOURCES as readonly string[]).includes(source);
}

export function assertValidKnowledgeSource(source: unknown, message = `Invalid knowledge source: ${source}.`): KnowledgeSource {
  if (!isValidKnowledgeSource(source)) {
    throw new Error(message);
  }
  return source;
}

export function validateBatchSize(
  value: unknown,
  {
    min = 1,
    max = MAX_KNOWLEDGE_BATCH_SIZE,
    message = `batchSize phải nằm trong khoảng ${min}–${max.toLocaleString('vi-VN')}.`,
  }: { min?: number; max?: number; message?: string } = {},
): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < min || value > max) {
    throw new RangeError(message);
  }
  return value;
}

export function validateReplaceSources(
  sources: unknown,
  message = 'Nguồn kiến thức cần thay thế không hợp lệ.',
): readonly string[] {
  if (
    !Array.isArray(sources) ||
    sources.some((source) => !isValidKnowledgeSource(source)) ||
    new Set(sources).size !== sources.length
  ) {
    throw new TypeError(message);
  }
  return sources as readonly string[];
}

export function validateKnowledgeQuestionAndAnswer(entry: UnknownRecord | null | undefined): { valid: boolean; error?: string } {
  if (!entry || typeof entry.question !== 'string' || !entry.question.trim()) {
    return { valid: false, error: 'Câu hỏi không được để trống.' };
  }
  if (entry.question.trim().length > KNOWLEDGE_RECORD_LIMITS.maxQuestionLength) {
    return { valid: false, error: `Câu hỏi tối đa ${KNOWLEDGE_RECORD_LIMITS.maxQuestionLength} ký tự.` };
  }
  if (typeof entry.answer !== 'string' || !entry.answer.trim()) {
    return { valid: false, error: 'Câu trả lời không được để trống.' };
  }
  if (entry.answer.trim().length > KNOWLEDGE_RECORD_LIMITS.maxAnswerLength) {
    return { valid: false, error: 'Câu trả lời tối đa 10.000 ký tự.' };
  }
  return { valid: true };
}

export function isValidVersionRecord(version: unknown): boolean {
  const record = asUnknownRecord(version);
  const content = asUnknownRecord(record?.content);
  return Boolean(
    record &&
    isValidKnowledgeSource(record.source) &&
    typeof record.recordId === 'string' && record.recordId.trim() &&
    typeof record.versionId === 'string' && record.versionId.trim() &&
    content &&
    content.id === record.recordId &&
    typeof content.question === 'string' &&
    typeof content.answer === 'string' &&
    typeof record.status === 'string' &&
    (KNOWLEDGE_VERSION_STATUSES as readonly string[]).includes(record.status) &&
    typeof record.createdAt === 'string' && !Number.isNaN(Date.parse(record.createdAt)) &&
    typeof record.recordedAt === 'string' && !Number.isNaN(Date.parse(record.recordedAt))
  );
}

export function isValidReviewProposal(proposal: unknown): boolean {
  const record = asUnknownRecord(proposal);
  const originalRecord = asUnknownRecord(record?.originalRecord);
  const proposedRecord = asUnknownRecord(record?.proposedRecord);
  return Boolean(
    record &&
    typeof record.proposalId === 'string' && record.proposalId.trim() &&
    isValidKnowledgeSource(record.source) &&
    typeof record.recordId === 'string' && record.recordId.trim() &&
    originalRecord && proposedRecord &&
    originalRecord.id === record.recordId &&
    typeof originalRecord.question === 'string' &&
    typeof originalRecord.answer === 'string' &&
    proposedRecord.id === record.recordId &&
    typeof proposedRecord.question === 'string' &&
    typeof proposedRecord.answer === 'string' &&
    typeof record.basedOnVersionId === 'string' && record.basedOnVersionId &&
    typeof record.status === 'string' &&
    (KNOWLEDGE_REVIEW_STATUSES as readonly string[]).includes(record.status) &&
    typeof record.createdAt === 'string' && !Number.isNaN(Date.parse(record.createdAt))
  );
}

export function buildRecordEmbeddingInput(
  question: unknown,
  answer: unknown,
  aliases?: unknown,
  keywords?: unknown,
): string {
  return [
    question || '',
    answer || '',
    ...(Array.isArray(aliases) ? aliases : []),
    ...(Array.isArray(keywords) ? keywords : []),
  ].join(' ');
}

export function getRecordEmbeddingInput(record: UnknownRecord | null | undefined): string {
  return buildRecordEmbeddingInput(
    record?.question,
    record?.answer,
    record?.aliases,
    record?.keywords,
  );
}

export function stripDerivedRecordFields(record: UnknownRecord, extraKeys: string[] = []): UnknownRecord {
  const snapshot: UnknownRecord = { ...record };
  delete snapshot.tokens;
  delete snapshot.sourceTokenIds;
  for (const key of extraKeys) {
    delete snapshot[key];
  }
  return snapshot;
}

const DERIVED_VERSION_SNAPSHOT_FIELDS = new Set([
  'normalizedQuestion',
  'normalizedAliases',
  'tokens',
  'sourceTokenIds',
  'vectorKeys',
  'pretrainedVector',
  'pretrainedEmbedding',
  'updatedAt',
]);

export function createRecordVersionSnapshot(record: unknown, extraDerivedKeys: string[] = []): unknown {
  const input = asUnknownRecord(record);
  if (!input) return record;
  const ignoredKeys = extraDerivedKeys.length
    ? new Set([...DERIVED_VERSION_SNAPSHOT_FIELDS, ...extraDerivedKeys])
    : DERIVED_VERSION_SNAPSHOT_FIELDS;
  return canonicalizeValue(Object.fromEntries(
    Object.entries(input).filter(([key]) => !ignoredKeys.has(key))
  ));
}

export function hasValidKnowledgeHistoryEntries(versions: unknown[] = [], reviews: unknown[] = []): boolean {
  const validVersions = Array.isArray(versions) && versions.every((version) => {
    const record = asUnknownRecord(version);
    return Boolean(record &&
      typeof record.source === 'string' &&
      typeof record.recordId === 'string' && typeof record.versionId === 'string'
    );
  });
  const validReviews = Array.isArray(reviews) && reviews.every((proposal) => {
    const record = asUnknownRecord(proposal);
    return Boolean(record && typeof record.proposalId === 'string');
  });
  return validVersions && validReviews;
}

export function collectUniqueApprovedRecords<TRecord extends UnknownRecord>(
  groups: Iterable<Iterable<TRecord>>,
  source: string | null = null,
  predicate: ((record: TRecord) => boolean) | null = null,
): TRecord[] {
  const unique = new Map<string, TRecord>();
  for (const group of groups) {
    for (const record of group) {
      if (!record || record.status !== 'approved' || (source && record.source !== source)) continue;
      if (predicate && !predicate(record)) continue;
      unique.set(JSON.stringify([record.source, record.id]), record);
    }
  }
  return [...unique.values()];
}

const SOURCE_PRIORITY = Object.freeze({ learned: 3, custom: 2, bundled: 1, pack: 0 });

interface KnowledgePage<TRecord, TCursor> {
  records: TRecord[];
  hasMore: boolean;
  nextCursor: TCursor;
}

function isSamePaginationCursor(left: unknown, right: unknown): boolean {
  if (Array.isArray(left) && Array.isArray(right)) {
    return left.length === right.length && left.every((value, index) => value === right[index]);
  }
  return Object.is(left, right);
}

export async function collectPaginatedRecords<TRecord, TCursor>(
  fetchPage: (cursor: TCursor) => Promise<KnowledgePage<TRecord, TCursor>>,
  { initialCursor }: { initialCursor?: TCursor } = {},
): Promise<TRecord[]> {
  const records: TRecord[] = [];
  let cursor = (initialCursor === undefined ? null : initialCursor) as TCursor;
  while (true) {
    const page = await fetchPage(cursor);
    records.push(...page.records);
    if (!page.hasMore) return records;
    const previousCursor = cursor;
    cursor = page.nextCursor;
    // A non-advancing cursor would re-read the same page forever; fail loudly
    // instead of silently returning a truncated collection.
    if (isSamePaginationCursor(previousCursor, cursor)) {
      throw new Error('Bộ phân trang không tiến triển; đã dừng để tránh lặp vô hạn.');
    }
  }
}

function buildRecordSearchTokens(record: UnknownRecord, source: string, id: string) {
  const aliases = uniqueTrimmedStrings([
    ...(Array.isArray(record.aliases) ? record.aliases : []),
    ...(Array.isArray(record.keywords) ? record.keywords : []),
  ], 100);
  const normalizedQuestion = normalizeText(record.question || '');
  const normalizedAliases = uniqueTrimmedStrings(
    aliases.map(normalizeText).filter((value) => value && value !== normalizedQuestion),
    100,
  );
  const tokenText = [
    record.question || '',
    record.answer || '',
    ...aliases,
    record.title || '',
    ...(Array.isArray(record.tags) ? record.tags : []),
  ].join(' ');
  const tokens = uniqueTrimmedStrings([
    ...normalizeText(tokenText).split(' '),
    ...normalizeSearchText(tokenText).split(' '),
  ].filter(Boolean), 160);
  return {
    aliases,
    normalizedQuestion,
    normalizedAliases,
    tokens,
    sourceTokenIds: tokens.map((token) => `${source}|${token}|${encodeURIComponent(id)}`),
  };
}

export function matchesRecordSearchQuery(
  record: UnknownRecord,
  normalizedQuery: string,
  foldedQuery = normalizeSearchText(normalizedQuery),
) {
  const searchable = [
    record.question,
    record.answer,
    ...(Array.isArray(record.keywords) ? record.keywords : []),
    ...(Array.isArray(record.aliases) ? record.aliases : []),
  ].join(' ');
  return normalizeText(searchable).includes(normalizedQuery) ||
    normalizeSearchText(searchable).includes(foldedQuery);
}

export function getRecordCategory(record: UnknownRecord | null | undefined): string {
  const raw = typeof record?.categoryId === 'string' && record.categoryId.trim()
    ? record.categoryId.trim()
    : (typeof record?.category === 'string' && record.category.trim() ? record.category.trim() : 'general');
  return raw;
}

export function normalizeCategoryFilter(categoryId: unknown = ''): string {
  if (typeof categoryId !== 'string') return '';
  const trimmed = categoryId.trim();
  return trimmed && trimmed !== 'all' ? trimmed : '';
}

export function matchesRecordCategory(record: UnknownRecord | null | undefined, categoryId: unknown = ''): boolean {
  const normalized = normalizeCategoryFilter(categoryId);
  if (!normalized) return true;
  return getRecordCategory(record) === normalized;
}

function tokenizeForDiff(text: unknown): string[] {
  if (typeof text !== 'string' || !text) return [];
  return text.match(/\S+\s*|\s+/g) || [];
}

interface DiffSegment {
  type: string;
  text: string;
}

interface TextDiffResult {
  changed: boolean;
  beforeSegments: DiffSegment[];
  afterSegments: DiffSegment[];
}

function pushDiffSegment(segments: DiffSegment[], type: string, text: string) {
  if (!text) return;
  const previous = segments[segments.length - 1];
  if (previous && previous.type === type) {
    previous.text += text;
  } else {
    segments.push({ type, text });
  }
}

/**
 * @param {string} [beforeText]
 * @param {string} [afterText]
 * @returns {{ changed: boolean, beforeSegments: Array<{ type: string, text: string }>, afterSegments: Array<{ type: string, text: string }> }}
 */
export function computeTextDiff(beforeText: unknown = '', afterText: unknown = ''): TextDiffResult {
  if (wasmTextNormalizer?.computeTextDiff) {
    const parsedDiff = tryWasmWithFallback('computeTextDiff', () => {
      const diff = JSON.parse(wasmTextNormalizer!.computeTextDiff!(
        typeof beforeText === 'string' ? beforeText : '',
        typeof afterText === 'string' ? afterText : '',
      )) as unknown;
      if (
        diff && typeof diff === 'object' &&
        typeof (diff as TextDiffResult).changed === 'boolean' &&
        Array.isArray((diff as TextDiffResult).beforeSegments) &&
        Array.isArray((diff as TextDiffResult).afterSegments)
      ) {
        return diff as TextDiffResult;
      }
      return undefined;
    });
    if (parsedDiff !== undefined) return parsedDiff;
  }
  const safeBefore = typeof beforeText === 'string' ? beforeText : '';
  const safeAfter = typeof afterText === 'string' ? afterText : '';
  if (safeBefore === safeAfter) {
    return {
      changed: false,
      beforeSegments: safeBefore ? [{ type: 'same', text: safeBefore }] : [],
      afterSegments: safeAfter ? [{ type: 'same', text: safeAfter }] : [],
    };
  }
  const left = tokenizeForDiff(safeBefore);
  const right = tokenizeForDiff(safeAfter);
  if (!left.length) {
    return {
      changed: Boolean(right.length),
      beforeSegments: [],
      afterSegments: safeAfter ? [{ type: 'added', text: safeAfter }] : [],
    };
  }
  if (!right.length) {
    return {
      changed: true,
      beforeSegments: safeBefore ? [{ type: 'removed', text: safeBefore }] : [],
      afterSegments: [],
    };
  }

  let prefix = 0;
  while (prefix < left.length && prefix < right.length && left[prefix] === right[prefix]) {
    prefix += 1;
  }
  let suffix = 0;
  while (
    suffix < left.length - prefix &&
    suffix < right.length - prefix &&
    left[left.length - 1 - suffix] === right[right.length - 1 - suffix]
  ) {
    suffix += 1;
  }

  const midLeft = left.slice(prefix, left.length - suffix);
  const midRight = right.slice(prefix, right.length - suffix);
  const prefixText = left.slice(0, prefix).join('');
  const suffixText = suffix > 0 ? left.slice(left.length - suffix).join('') : '';

  const beforeSegments: DiffSegment[] = [];
  const afterSegments: DiffSegment[] = [];
  if (prefixText) {
    pushDiffSegment(beforeSegments, 'same', prefixText);
    pushDiffSegment(afterSegments, 'same', prefixText);
  }

  if (midLeft.length * midRight.length <= 24000) {
    const rows = midLeft.length + 1;
    const cols = midRight.length + 1;
    const dp = new Uint16Array(rows * cols);
    for (let i = midLeft.length - 1; i >= 0; i -= 1) {
      for (let j = midRight.length - 1; j >= 0; j -= 1) {
        dp[i * cols + j] = midLeft[i] === midRight[j]
          ? 1 + dp[(i + 1) * cols + (j + 1)]
          : Math.max(dp[(i + 1) * cols + j], dp[i * cols + (j + 1)]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < midLeft.length && j < midRight.length) {
      if (midLeft[i] === midRight[j]) {
        pushDiffSegment(beforeSegments, 'same', midLeft[i]);
        pushDiffSegment(afterSegments, 'same', midRight[j]);
        i += 1;
        j += 1;
      } else if (dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)]) {
        pushDiffSegment(beforeSegments, 'removed', midLeft[i]);
        i += 1;
      } else {
        pushDiffSegment(afterSegments, 'added', midRight[j]);
        j += 1;
      }
    }
    while (i < midLeft.length) {
      pushDiffSegment(beforeSegments, 'removed', midLeft[i]);
      i += 1;
    }
    while (j < midRight.length) {
      pushDiffSegment(afterSegments, 'added', midRight[j]);
      j += 1;
    }
  } else {
    if (midLeft.length) pushDiffSegment(beforeSegments, 'removed', midLeft.join(''));
    if (midRight.length) pushDiffSegment(afterSegments, 'added', midRight.join(''));
  }

  if (suffixText) {
    pushDiffSegment(beforeSegments, 'same', suffixText);
    pushDiffSegment(afterSegments, 'same', suffixText);
  }

  return { changed: true, beforeSegments, afterSegments };
}

export function selectRarestKeys<TRecord extends UnknownRecord>(
  counts: TRecord[],
  maxKeys = 6,
  keyField = 'key',
): TRecord[] {
  return counts
    .filter((item) => Number(item.count) > 0)
    .sort((left, right) => Number(left.count) - Number(right.count) || String(left[keyField]).localeCompare(String(right[keyField])))
    .slice(0, maxKeys);
}

export function rankLexicalCandidates<TRecord extends UnknownRecord>(
  rawRecords: TRecord[],
  {
    queryTokens,
    normalizedQuery,
    source = null,
    maxCandidates = 1200,
  }: {
    queryTokens: string[];
    normalizedQuery: string;
    source?: string | null;
    maxCandidates?: number;
  },
) {
  if (
    wasmTextNormalizer?.rankLexicalCandidates &&
    Array.isArray(rawRecords) &&
    Array.isArray(queryTokens) &&
    Number.isSafeInteger(maxCandidates) &&
    maxCandidates >= 0
  ) {
    const ranked = tryWasmWithFallback('lexical ranking', () => {
      const rankedIndices = JSON.parse(wasmTextNormalizer!.rankLexicalCandidates!(
        JSON.stringify(rawRecords),
        JSON.stringify(queryTokens),
        normalizedQuery,
        source,
        maxCandidates,
      )) as unknown;
      if (
        Array.isArray(rankedIndices) &&
        rankedIndices.every((index) => typeof index === 'number' && Number.isSafeInteger(index) && index >= 0 && index < rawRecords.length)
      ) {
        return (rankedIndices as number[]).map((index) => rawRecords[index]);
      }
      return undefined;
    });
    if (ranked !== undefined) return ranked;
  }

  const byIdentity = new Map<string, TRecord>();
  for (const record of rawRecords) {
    if (!record || record.status !== 'approved' || (source && record.source !== source)) continue;
    const identity = `${String(record.id)}::${String(record.normalizedQuestion)}`;
    const existing = byIdentity.get(identity);
    if (!existing || (SOURCE_PRIORITY[record.source as keyof typeof SOURCE_PRIORITY] ?? 0) > (SOURCE_PRIORITY[existing.source as keyof typeof SOURCE_PRIORITY] ?? 0)) {
      byIdentity.set(identity, record);
    }
  }
  return [...byIdentity.values()]
    .map((record) => {
      const recordTokens = new Set(
        Array.isArray(record.tokens) ? record.tokens : [],
      );
      const matchedTokenCount = queryTokens.reduce(
        (count, token) => count + Number(recordTokens.has(token)),
        0,
      );
      return {
        record,
        exactQuestion: Number(record.normalizedQuestion === normalizedQuery),
        exactAlias: Number(
          Array.isArray(record.normalizedAliases)
            ? record.normalizedAliases.includes(normalizedQuery)
            : undefined,
        ),
        matchedTokenCount,
        tokenCoverage: matchedTokenCount / Math.max(1, queryTokens.length),
      };
    })
    .sort((left, right) =>
      right.exactQuestion - left.exactQuestion ||
      right.exactAlias - left.exactAlias ||
      right.tokenCoverage - left.tokenCoverage ||
      right.matchedTokenCount - left.matchedTokenCount ||
      (SOURCE_PRIORITY[right.record.source as keyof typeof SOURCE_PRIORITY] ?? 0) - (SOURCE_PRIORITY[left.record.source as keyof typeof SOURCE_PRIORITY] ?? 0) ||
      String(left.record.id).localeCompare(String(right.record.id))
    )
    .slice(0, maxCandidates)
    .map(({ record }) => record);
}

export function rankVectorMatches<TRecord extends UnknownRecord>(
  records: TRecord[],
  scoreFn: (record: TRecord) => number,
  { limit = 20, minScore = 0.05 }: { limit?: number; minScore?: number } = {},
) {
  return records
    .map((record) => ({ record, score: scoreFn(record) }))
    .filter((item) => item.score >= minScore)
    .sort((left, right) =>
      right.score - left.score ||
      String(left.record.source || '').localeCompare(String(right.record.source || '')) ||
      String(left.record.id || '').localeCompare(String(right.record.id || ''))
    )
    .slice(0, limit);
}

export function mergeHybridRankedCandidates<TRecord extends UnknownRecord>(
  vectorResults: Array<{ record: TRecord }>,
  lexicalRecords: TRecord[],
  maxCandidates: number,
): TRecord[] {
  const merged = new Map<string, TRecord>();
  for (const item of vectorResults) {
    const record = item.record;
    merged.set(JSON.stringify([record.source, record.id]), record);
  }
  for (const record of lexicalRecords) {
    const identity = JSON.stringify([record.source, record.id]);
    if (!merged.has(identity)) merged.set(identity, record);
  }
  return [...merged.values()].slice(0, maxCandidates);
}

export function isWasmMultiThreadingSupported() {
  const isolated = typeof self !== 'undefined'
    ? Boolean(self.crossOriginIsolated)
    : Boolean(typeof globalThis !== 'undefined' && globalThis.crossOriginIsolated);
  return isolated && typeof SharedArrayBuffer !== 'undefined';
}

export function resolveOptimalWasmThreads() {
  if (!isWasmMultiThreadingSupported()) return 1;
  const cores = typeof navigator !== 'undefined'
    ? (Number(navigator.hardwareConcurrency) || 4)
    : 4;
  if (cores <= 2) return Math.max(1, cores);
  return Math.min(8, cores - 1);
}

interface TransformersOnnxWasmEnv {
  proxy?: boolean;
  simd?: boolean;
  numThreads?: number;
  wasmPaths?: unknown;
}

interface TransformersModuleLike {
  env?: {
    useBrowserCache?: boolean;
    useWasmCache?: boolean;
    cacheKey?: string;
    allowRemoteModels?: boolean;
    allowLocalModels?: boolean;
    backends?: {
      onnx?: {
        wasm?: TransformersOnnxWasmEnv;
        webgpu?: { powerPreference?: unknown };
      };
      versions?: { web?: string };
    };
  };
}

export function configureOnnxWasmPaths(transformers: unknown, device = 'wasm') {
  const wasmEnv = (transformers as TransformersModuleLike | null | undefined)
    ?.env?.backends?.onnx?.wasm;
  if (!wasmEnv) return;
  wasmEnv.proxy = false;
  wasmEnv.simd = true;
  wasmEnv.numThreads = device === 'webgpu' ? 1 : resolveOptimalWasmThreads();
  // @huggingface/transformers defaults wasmPaths to the WebGPU .asyncify build,
  // which omits CPU GatherBlockQuantized needed by quantized models on WASM.
  const suffix = device === 'webgpu' ? '.asyncify' : '';
  const current = wasmEnv.wasmPaths;
  if (typeof current === 'string') {
    wasmEnv.wasmPaths = {
      mjs: `${current}ort-wasm-simd-threaded${suffix}.mjs`,
      wasm: `${current}ort-wasm-simd-threaded${suffix}.wasm`,
    };
    return;
  }
  const currentPaths = current as { mjs?: unknown; wasm?: unknown } | null | undefined;
  if (typeof currentPaths?.mjs === 'string' && typeof currentPaths?.wasm === 'string') {
    wasmEnv.wasmPaths = {
      mjs: currentPaths.mjs.replace(
        /ort-wasm-simd-threaded(?:\.(?:asyncify|jsep|jspi))?\.mjs/,
        `ort-wasm-simd-threaded${suffix}.mjs`
      ),
      wasm: currentPaths.wasm.replace(
        /ort-wasm-simd-threaded(?:\.(?:asyncify|jsep|jspi))?\.wasm/,
        `ort-wasm-simd-threaded${suffix}.wasm`
      ),
    };
    return;
  }
  const version = (transformers as TransformersModuleLike | null | undefined)
    ?.env?.backends?.versions?.web;
  if (version) {
    const prefix = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${version}/dist/`;
    wasmEnv.wasmPaths = {
      mjs: `${prefix}ort-wasm-simd-threaded${suffix}.mjs`,
      wasm: `${prefix}ort-wasm-simd-threaded${suffix}.wasm`,
    };
  }
}

export function configureTransformersEnv<T>(transformers: T, {
  device = null,
  cacheKey = null,
  allowRemoteModels = undefined,
  allowLocalModels = undefined,
  clearWebGpuPowerPreference = false,
}: {
  device?: string | null;
  cacheKey?: string | null;
  allowRemoteModels?: boolean;
  allowLocalModels?: boolean;
  clearWebGpuPowerPreference?: boolean;
} = {}): T {
  const env = (transformers as TransformersModuleLike | null | undefined)?.env;
  if (!env) return transformers;
  env.useBrowserCache = true;
  env.useWasmCache = true;
  if (cacheKey) env.cacheKey = cacheKey;
  if (allowRemoteModels !== undefined) env.allowRemoteModels = allowRemoteModels;
  if (allowLocalModels !== undefined) env.allowLocalModels = allowLocalModels;
  if (clearWebGpuPowerPreference && env.backends?.onnx?.webgpu) {
    env.backends.onnx.webgpu.powerPreference = undefined;
  }
  if (device !== null) {
    configureOnnxWasmPaths(transformers, device);
  }
  return transformers;
}

export function normalizeRecordVerification(record: UnknownRecord | null | undefined) {
  const verified = record?.verified === true;
  const rawResolution = record?.conflictResolution;
  const conflictResolution =
    typeof rawResolution === 'string' && rawResolution.trim()
      ? rawResolution.trim()
      : null;
  return { verified, conflictResolution };
}

export function isSkipConflictResolution(resolution: unknown): boolean {
  return resolution === 'keep_existing' || resolution === 'skip';
}

export function pickRecordVerification(record: UnknownRecord | null | undefined) {
  const { verified, conflictResolution } = normalizeRecordVerification(record);
  if (!verified) return {};
  return { verified: true, conflictResolution };
}

export function stampVerifiedRecord<T extends UnknownRecord>(record: T, conflictResolution: unknown): T {
  return {
    ...record,
    verified: true,
    conflictResolution,
  } as T;
}

export function resolveRecordConflictPolicy(record: UnknownRecord | null | undefined, fallbackPolicy: string = 'replace'): string {
  if (record?.verified === true) {
    if (isSkipConflictResolution(record.conflictResolution)) {
      return 'skip';
    }
    if (record.conflictResolution === 'replace' || record.conflictResolution === 'keep_separate') {
      return 'replace';
    }
    return fallbackPolicy === 'skip' ? 'skip' : 'replace';
  }
  return fallbackPolicy;
}

export function getNextMonotonicVersionTimestamp(versions: UnknownRecord[] = [], referenceIso = new Date().toISOString()) {
  const latestTimestamp = versions.reduce((latest, version) => {
    const recordedAt = version?.recordedAt;
    const timestamp = Date.parse(typeof recordedAt === 'string' ? recordedAt : '');
    return Number.isFinite(timestamp) ? Math.max(latest, timestamp) : latest;
  }, 0);
  const referenceMs = Date.parse(referenceIso);
  const baselineMs = Number.isFinite(referenceMs) ? referenceMs : Date.now();
  return new Date(Math.max(baselineMs, latestTimestamp + 1)).toISOString();
}

export function mergePretrainedEmbeddingSnapshot(
  current: UnknownRecord | null | undefined,
  indexedSnapshot: UnknownRecord | null | undefined,
  embeddingFields: UnknownRecord,
): UnknownRecord | null {
  if (!current || !indexedSnapshot ||
    getRecordEmbeddingInput(current) !== getRecordEmbeddingInput(indexedSnapshot)) {
    return null;
  }
  return { ...current, ...embeddingFields };
}

interface KnowledgeRecordMessages {
  invalidObject?: string;
  invalidSource?: string;
  emptyId?: string;
  invalidId?: string;
  invalidQuestion?: (id: string) => string;
  invalidAnswer?: (id: string) => string;
}

export function normalizeKnowledgeRecordBase(
  record: unknown,
  source: unknown = 'pack',
  {
    fallbackId = undefined,
    messages = {},
  }: {
    fallbackId?: unknown;
    messages?: KnowledgeRecordMessages;
  } = {},
) {
  const input = asUnknownRecord(record);
  if (!input) {
    throw new TypeError(messages.invalidObject || 'Bản ghi kiến thức phải là một object.');
  }
  const validSource = assertValidKnowledgeSource(source, messages.invalidSource);

  const candidateId = input.id ?? fallbackId;
  const rawId = typeof candidateId === 'string' ? candidateId.trim() : '';
  if (!rawId) {
    throw new Error(messages.emptyId || 'Bản ghi kiến thức cần ID không được để trống.');
  }
  const packId = validSource === 'pack' && typeof input.packId === 'string' ? input.packId : null;
  const packPrefix = packId ? `${packId}:` : '';
  const id = validSource === 'pack' && packId
    ? (rawId.startsWith(packPrefix) ? rawId : `${packId}:${rawId}`)
    : rawId;
  if (!id || id.length > 160) {
    throw new Error(messages.invalidId || 'Bản ghi kiến thức cần ID hợp lệ (tối đa 160 ký tự).');
  }

  const question = typeof input.question === 'string' && input.question.trim()
    ? input.question.trim()
    : (typeof input.title === 'string' && input.title.trim()
      ? input.title.trim()
      : (Array.isArray(input.keywords) ? input.keywords.join(' ').trim() : ''));
  const answer = typeof input.answer === 'string'
    ? input.answer.trim()
    : (typeof input.content === 'string' ? input.content.trim() : '');
  if (!question || question.length > 5000) {
    throw new Error(
      messages.invalidQuestion?.(id) || `Bản ghi "${id}" cần câu hỏi hoặc tiêu đề (tối đa 5.000 ký tự).`,
    );
  }
  if (!answer || answer.length > 100000) {
    throw new Error(
      messages.invalidAnswer?.(id) || `Bản ghi "${id}" cần nội dung trả lời (tối đa 100.000 ký tự).`,
    );
  }

  const tokenFields = buildRecordSearchTokens({
    ...input,
    id,
    source: validSource,
    question,
    answer,
  }, validSource, id);

  return {
    normalized: {
      ...input,
      id,
      source: validSource,
      packId,
      question,
      answer,
      keywords: uniqueTrimmedStrings(input.keywords || tokenFields.aliases, 100),
      aliases: tokenFields.aliases,
      normalizedQuestion: tokenFields.normalizedQuestion,
      normalizedAliases: tokenFields.normalizedAliases,
      tokens: tokenFields.tokens,
      sourceTokenIds: tokenFields.sourceTokenIds,
      locale: typeof input.locale === 'string' ? input.locale : 'vi',
      categoryId: typeof input.categoryId === 'string'
        ? input.categoryId
        : (typeof input.category === 'string' ? input.category : 'general'),
      status: input.status === undefined || input.status === 'approved' || input.status === 'published'
        ? 'approved'
        : 'pending',
      trustLevel: typeof input.trustLevel === 'string' &&
        ['user_provided', 'curated', 'source_verified'].includes(input.trustLevel)
        ? input.trustLevel
        : 'user_provided',
      ...normalizeRecordVerification(input),
      updatedAt: typeof input.updatedAt === 'string'
        ? input.updatedAt
        : new Date().toISOString(),
    },
    aliases: tokenFields.aliases,
  };
}

export const KNOWLEDGE_SOURCE_LABELS = {
  origin: {
    learned: 'Người dùng dạy',
    user_learning: 'Người dùng dạy',
    custom: 'Kho tùy chỉnh',
    pack: 'Gói kiến thức',
    bundled: 'Kho đóng gói',
    fallback: 'Kho tri thức',
  },
  short: {
    learned: 'Đã học',
    user_learning: 'Đã học',
    custom: 'Tùy chỉnh',
    pack: 'Gói mở rộng',
    bundled: 'Đóng gói',
    fallback: 'Đã học',
  },
} as const;

export function formatKnowledgeSourceLabel(
  source: unknown,
  variant: 'origin' | 'short' = 'origin',
): string {
  const table = KNOWLEDGE_SOURCE_LABELS[variant];
  const key = typeof source === 'string' ? source.trim() : '';
  return (table as Record<string, string>)[key] || table.fallback;
}

export const DEMF_QUERY_FILLER_TOKENS = new Set([
  'là', 'gì', 'nào', 'sao', 'vậy', 'thế', 'có', 'không', 'được', 'cho', 'tôi',
  'mình', 'bạn', 'em', 'anh', 'chị', 'của', 'và', 'hay', 'hoặc', 'với', 'trong',
  'ngoài', 'trên', 'dưới', 'về', 'đến', 'từ', 'khi', 'nếu', 'thì', 'mà', 'để',
  'như', 'cần', 'muốn', 'hỏi', 'biết', 'xin', 'vui', 'lòng', 'nhé', 'nha', 'ạ',
  'ơi', 'này', 'kia', 'đó', 'ấy', 'các', 'những', 'một', 'bị', 'bởi', 'theo',
  'is', 'are', 'am', 'the', 'a', 'an', 'of', 'in', 'on', 'for', 'with', 'to',
  'what', 'how', 'why', 'when', 'where', 'who', 'please', 'about', 'can', 'you',
]);

const DEMF_TOKEN_REGEX = /[\p{L}\p{M}\p{N}]+(?:[\/.-][\p{L}\p{M}\p{N}]+)*/gu;
const DEMF_CLAUSE_REGEX =
  /(?:điều|khoản|mục|chương|điểm|phụ\s+lục|dieu|khoan|muc|chuong|diem|phu\s+luc)\s+\d+(?:[a-z\p{L}\/.-]*[\da-z\p{L}])?/giu;

export function foldVietnameseText(value: unknown): string {
  if (typeof value !== 'string' || !value) return '';
  return value
    .normalize('NFC')
    .replace(/[đĐ]/g, 'd')
    .normalize('NFD')
    .replace(/(\p{Script=Latin})\p{M}+/gu, '$1')
    .normalize('NFC')
    .toLowerCase();
}

export function tokenizeDemfText(value: unknown): string[] {
  if (typeof value !== 'string') return [];
  const normalized = value.normalize('NFC').toLowerCase().trim();
  if (!normalized) return [];
  return normalized.match(DEMF_TOKEN_REGEX) ?? [];
}

export function extractDocumentIdentifiers(value: unknown): string[] {
  if (typeof value !== 'string' || !value.trim()) return [];
  const normalized = value.normalize('NFC').toLowerCase();
  const seen = new Set<string>();
  const addVariant = (raw: string) => {
    const cleaned = raw.replace(/\s+/g, ' ').trim();
    if (!cleaned) return;
    seen.add(cleaned);
    const folded = foldVietnameseText(cleaned);
    if (folded) seen.add(folded);
  };

  const tokens = tokenizeDemfText(normalized);
  for (let i = 0; i < tokens.length; i += 1) {
    const token = tokens[i];
    const hasDigit = /\d/.test(token);
    const hasDelimiter = /[\/.-]/.test(token);
    const hasLetter = /\p{L}/u.test(token);
    const isLongNumber = /^\d{3,}$/.test(token);
    const isCodeToken = (hasDelimiter && (hasDigit || token.length >= 4)) || (hasLetter && hasDigit) || isLongNumber;
    if (isCodeToken) {
      addVariant(token);
    }
  }

  const clauseMatches = normalized.match(DEMF_CLAUSE_REGEX);
  if (clauseMatches) {
    for (let i = 0; i < clauseMatches.length; i += 1) {
      addVariant(clauseMatches[i]);
    }
  }

  return [...seen];
}

export function computeQueryCoverage(
  query: string,
  question: string,
  answer: string,
  keywords: unknown = [],
): number {
  const queryTokens = tokenizeDemfText(query);
  if (queryTokens.length === 0) return 0;

  const meaningful: string[] = [];
  const seenQuery = new Set<string>();
  for (let i = 0; i < queryTokens.length; i += 1) {
    const token = queryTokens[i];
    const folded = foldVietnameseText(token);
    if (DEMF_QUERY_FILLER_TOKENS.has(token) || DEMF_QUERY_FILLER_TOKENS.has(folded)) {
      continue;
    }
    if (!/\d/.test(token) && token.length < 2) continue;
    if (!seenQuery.has(folded)) {
      seenQuery.add(folded);
      meaningful.push(folded);
    }
  }

  const targetTokens = meaningful.length > 0
    ? meaningful
    : [...new Set(queryTokens.map(foldVietnameseText).filter(Boolean))];
  if (targetTokens.length === 0) return 0;

  const docText = [
    question,
    answer,
    ...(Array.isArray(keywords) ? keywords.filter((item): item is string => typeof item === 'string') : []),
  ].join(' ');
  const docTokens = tokenizeDemfText(docText);
  const docSet = new Set<string>();
  for (let i = 0; i < docTokens.length; i += 1) {
    docSet.add(docTokens[i]);
    docSet.add(foldVietnameseText(docTokens[i]));
  }

  let matched = 0;
  for (let i = 0; i < targetTokens.length; i += 1) {
    if (docSet.has(targetTokens[i])) matched += 1;
  }
  return matched / targetTokens.length;
}




