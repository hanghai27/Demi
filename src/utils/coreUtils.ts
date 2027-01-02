import { prepareComparableText, scorePreparedPair } from '../engines/engines.ts';

// === Section 1: Text Normalization, Hashing & Pagination ===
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
  foldVietnameseText?: (value: string) => string;
  tokenizeDemfText?: (value: string) => string[];
  extractDocumentIdentifiers?: (value: string) => string[];
  computeQueryCoverage?: (query: string, question: string, answer: string, keywordsJson: string) => number;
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

export interface WasmBackupReconcileEngine {
  sha256Hex?: (input: string) => string;
  computeRecordFingerprint?: (question: string, answer: string) => string;
  nextBackupChainHash?: (prevChain: string, chunkIndex: number, chunkChecksum: string) => string;
  semanticDuplicate?: (leftJson: string, rightJson: string, threshold: number) => boolean;
  createKnowledgeExportReport?: (
    baseDataJson: string,
    learnedEntriesJson: string,
    threshold: number,
  ) => string;
  parseBackupNdjsonLine?: (rawLine: string) => string;
  validateStreamBackupHeader?: (headerJson: string) => string;
  verifyBackupChunkLine?: (
    itemJson: string,
    recordsPayloadJson: string,
    expectedChunkIndex: number,
    prevChain: string,
    headerVersion: number,
    allowedSourcesJson: string,
  ) => string;
  validateBackupNdjson?: (ndjson: string, allowedSourcesJson: string) => string;
}

let wasmBackupReconcileEngine: WasmBackupReconcileEngine | null = null;

export function installWasmBackupReconcileEngine(engine: WasmBackupReconcileEngine | null) {
  wasmBackupReconcileEngine = engine;
}

export function getWasmBackupReconcileEngine(): WasmBackupReconcileEngine | null {
  return wasmBackupReconcileEngine;
}

export interface WasmStorageOpsEngine {
  queryKnowledgePage?: (recordsJson: string, queryJson: string) => string;
  prepareWriteBatches?: (recordsJson: string, source: string, batchSize: number) => string;
  computeGenerationChainChecksum?: (pagePayloadsJson: string) => string;
  validateGenerationTransition?: (
    fromStatus: string,
    toStatus: string,
    checksum: string | null,
  ) => boolean;
  validateRestoreStageTransition?: (fromStatus: string, toStatus: string) => boolean;
  summarizeKnowledgeCorpus?: (recordsJson: string) => string;
}

let wasmStorageOpsEngine: WasmStorageOpsEngine | null = null;

export function installWasmStorageOpsEngine(engine: WasmStorageOpsEngine | null) {
  wasmStorageOpsEngine = engine;
}

export function getWasmStorageOpsEngine(): WasmStorageOpsEngine | null {
  return wasmStorageOpsEngine;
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

export function isAbortError(error: unknown): boolean {
  if (error === null || typeof error !== 'object') return false;
  const candidate = error as { name?: unknown; code?: unknown };
  return candidate.name === 'AbortError' || candidate.code === 'ABORT_ERR';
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

export const MAX_WASM_LLM_THREADS = 2;
export const MIN_CORES_FOR_MULTI_THREAD_WASM = 4;

export function isWasmMultiThreadingSupported(): boolean {
  const isolated = typeof self !== 'undefined'
    ? Boolean(self.crossOriginIsolated)
    : Boolean(typeof globalThis !== 'undefined' && globalThis.crossOriginIsolated);
  return isolated && typeof SharedArrayBuffer !== 'undefined';
}

export function shouldUseOfflineEmbeddingOnly(): boolean {
  const cores = typeof navigator !== 'undefined'
    ? navigator.hardwareConcurrency
    : undefined;
  if (cores === undefined || !Number.isFinite(cores)) return false;
  return cores <= MIN_CORES_FOR_MULTI_THREAD_WASM;
}

export function resolveOptimalWasmThreads(threadLimit?: number): number {
  if (!isWasmMultiThreadingSupported()) return 1;
  const cores = typeof navigator !== 'undefined'
    ? navigator.hardwareConcurrency ?? 2
    : 2;
  if (!Number.isFinite(cores) || cores < MIN_CORES_FOR_MULTI_THREAD_WASM) {
    return 1;
  }
  const budget = Math.min(MAX_WASM_LLM_THREADS, Math.max(1, cores - 2));
  if (threadLimit === undefined) return budget;
  return Math.max(1, Math.min(budget, Math.floor(threadLimit)));
}

export function getOnnxSessionOptions(device = 'wasm'): {
  enableCpuMemArena?: boolean;
  enableMemPattern: boolean;
} {
  return device === 'wasm'
    ? { enableCpuMemArena: false, enableMemPattern: false }
    : { enableMemPattern: false };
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
        versions?: { web?: string };
      };
    };
  };
}

export function configureOnnxWasmPaths(
  transformers: unknown,
  device = 'wasm',
  threadLimit?: number,
): number {
  const appliedThreads = device === 'webgpu'
    ? 1
    : resolveOptimalWasmThreads(threadLimit);
  const wasmEnv = (transformers as TransformersModuleLike | null | undefined)
    ?.env?.backends?.onnx?.wasm;
  if (!wasmEnv) return appliedThreads;
  wasmEnv.proxy = false;
  wasmEnv.simd = true;
  wasmEnv.numThreads = appliedThreads;
  // @huggingface/transformers defaults wasmPaths to the WebGPU .asyncify build,
  // which omits CPU GatherBlockQuantized needed by quantized models on WASM.
  const suffix = device === 'webgpu' ? '.asyncify' : '';
  const current = wasmEnv.wasmPaths;
  if (typeof current === 'string') {
    wasmEnv.wasmPaths = {
      mjs: `${current}ort-wasm-simd-threaded${suffix}.mjs`,
      wasm: `${current}ort-wasm-simd-threaded${suffix}.wasm`,
    };
    return appliedThreads;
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
    return appliedThreads;
  }
  const version = (transformers as TransformersModuleLike | null | undefined)
    ?.env?.backends?.onnx?.versions?.web;
  if (version) {
    const prefix = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${version}/dist/`;
    wasmEnv.wasmPaths = {
      mjs: `${prefix}ort-wasm-simd-threaded${suffix}.mjs`,
      wasm: `${prefix}ort-wasm-simd-threaded${suffix}.wasm`,
    };
  }
  return appliedThreads;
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
  if (wasmTextNormalizer?.foldVietnameseText) {
    const wasmResult = tryWasmWithFallback('foldVietnameseText', () =>
      wasmTextNormalizer!.foldVietnameseText!(value),
    );
    if (typeof wasmResult === 'string') return wasmResult;
  }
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
  if (wasmTextNormalizer?.tokenizeDemfText) {
    const wasmResult = tryWasmWithFallback('tokenizeDemfText', () =>
      wasmTextNormalizer!.tokenizeDemfText!(value),
    );
    if (Array.isArray(wasmResult)) return wasmResult;
  }
  const normalized = value.normalize('NFC').toLowerCase().trim();
  if (!normalized) return [];
  return normalized.match(DEMF_TOKEN_REGEX) ?? [];
}

export function extractDocumentIdentifiers(value: unknown): string[] {
  if (typeof value !== 'string' || !value.trim()) return [];
  if (wasmTextNormalizer?.extractDocumentIdentifiers) {
    const wasmResult = tryWasmWithFallback('extractDocumentIdentifiers', () =>
      wasmTextNormalizer!.extractDocumentIdentifiers!(value),
    );
    if (Array.isArray(wasmResult)) return wasmResult;
  }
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
  if (wasmTextNormalizer?.computeQueryCoverage) {
    const safeKeywords = Array.isArray(keywords)
      ? keywords.filter((item): item is string => typeof item === 'string')
      : [];
    const wasmResult = tryWasmWithFallback('computeQueryCoverage', () =>
      wasmTextNormalizer!.computeQueryCoverage!(query, question, answer, JSON.stringify(safeKeywords)),
    );
    if (typeof wasmResult === 'number' && Number.isFinite(wasmResult)) {
      return wasmResult;
    }
  }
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





/** Maximum accepted knowledge import, pack, or backup file size in bytes (128 MiB). */
export const MAX_KNOWLEDGE_PACK_BYTES = 128 * 1024 * 1024;
export const MAX_KNOWLEDGE_PACK_RECORDS = 100_000;


// === Section 2: Chat History, Backup Schema & Conflict Resolution ===
export const CHAT_STORAGE_KEY = 'demi_atgt_chat_history_v1';
export const CUSTOM_KNOWLEDGE_KEY = 'demi_atgt_custom_knowledge_v1';
export const CUSTOM_KNOWLEDGE_BASE_KEY = 'demi_atgt_custom_knowledge_base_v1';

const KNOWLEDGE_LIMITS = Object.freeze({
  // The SQLite knowledge store is authoritative; these limits validate legacy JSON imports/backups.
  // Keep them high enough to avoid silently rejecting large local knowledge stores.
  maxFileEntries: KNOWLEDGE_RECORD_LIMITS.maxEntries,
  maxCustomEntries: KNOWLEDGE_RECORD_LIMITS.maxEntries,
  maxKeywordsPerEntry: KNOWLEDGE_RECORD_LIMITS.maxKeywordsPerEntry,
  maxKeywordLength: KNOWLEDGE_RECORD_LIMITS.maxKeywordLength,
  maxQuestionLength: KNOWLEDGE_RECORD_LIMITS.maxQuestionLength,
  maxAnswerLength: KNOWLEDGE_RECORD_LIMITS.maxAnswerLength,
});


export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

interface StoredChatMessage extends UnknownRecord {
  id: string;
  sender: 'user' | 'bot';
  text: string;
  time?: string;
  isStreaming?: boolean;
}

interface KnowledgeQaRecord extends UnknownRecord {
  id: string;
  answer: string;
  keywords: string[];
}

interface UnknownQuestionRecord extends UnknownRecord {
  question: string;
  createdAt?: string;
}

interface LearningHistoryRecord extends UnknownRecord {
  action: string;
  at?: string;
  before?: unknown;
}

interface LearningSettingsRecord extends UnknownRecord {
  learningCount?: number;
}

interface BackupStoragePayload {
  [key: string]: unknown;
}

interface BackupKnowledgeHistory {
  versions: unknown[];
  reviews: unknown[];
}

interface KnowledgeFilePayload extends UnknownRecord {
  suggestedQuestions?: unknown;
  legalSources?: unknown;
  qaData: KnowledgeQaRecord[];
}

interface ValidatedBackupPayload {
  format: string;
  schemaVersion: number;
  app: string;
  exportedAt: string;
  bundledKnowledge: KnowledgeFilePayload;
  storage: BackupStoragePayload;
  knowledgeHistory: BackupKnowledgeHistory;
  [key: string]: unknown;
}

interface BackupWarningOptions {
  onWarning?: (warning: string) => void;
}

export interface ExportProgressInfo {
  stage: string;
  processed: number;
  total: number;
  label?: string;
}

interface ExportReportOptions {
  onProgress?: (progress: ExportProgressInfo) => void;
  signal?: AbortSignal;
  chunkSize?: number;
  yieldBetweenChunks?: boolean;
}

interface ConflictResolutionChoice {
  action: 'replace' | 'keep_separate' | 'keep_existing' | 'skip';
  deleteOld: boolean;
}

interface ExportCandidateRecord extends UnknownRecord {
  question: string;
  answer: string;
  id?: string;
}

interface ExportConflictRecord extends UnknownRecord {
  learnedIndex: number;
  entry: ExportCandidateRecord;
  existingIndex?: number;
  existing?: UnknownRecord;
  reason?: string;
  sameAnswer?: boolean;
}

interface ExportResolutionRecord extends UnknownRecord {
  action: string;
  recordId: string;
  learnedId?: string;
  question: string;
  previousQuestion?: string;
  previousAnswer?: string;
  selectedAnswer?: string | null;
  deleteOld?: boolean;
  deletedRecordId?: string;
}

interface KnowledgeExportStats {
  original: number;
  learned: number;
  added: number;
  duplicates: number;
  conflicts: number;
  skipped: number;
  total: number;
}

export interface KnowledgeExportReport {
  data: UnknownRecord & { qaData: KnowledgeQaRecord[] };
  conflicts: ExportConflictRecord[];
  duplicates: ExportConflictRecord[];
  resolutions: ExportResolutionRecord[];
  stats: KnowledgeExportStats;
}

interface SemanticPhraseEntry {
  entryIndex: number;
  prepared: ReturnType<typeof prepareComparableText>;
}

interface ExportReportState {
  qaData: KnowledgeQaRecord[];
  ids: Map<unknown, number>;
  semanticIndex: ReturnType<typeof createSemanticPhraseIndex>;
  added: KnowledgeQaRecord[];
  duplicates: ExportConflictRecord[];
  conflicts: ExportConflictRecord[];
  resolutions: ExportResolutionRecord[];
  skipped: number;
}

interface ResolutionRecordParams {
  action: string;
  recordId: string;
  learnedId?: string;
  question: string;
  previousQuestion?: string;
  previousAnswer?: string;
  selectedAnswer?: string | null;
  deleteOld?: boolean;
  deletedRecordId?: string;
}

function resolveStorage(customStorage?: StorageLike | null): StorageLike | null {
  if (customStorage) {
    return customStorage;
  }
  if (typeof window !== 'undefined') {
    try {
      return window.localStorage;
    } catch (error) {
      console.error('Không thể truy cập localStorage:', error);
    }
  }
  return null;
}

function validateKnowledgeEntries(
  entries: unknown,
  maxEntries: number = KNOWLEDGE_LIMITS.maxFileEntries,
  { clone = true }: { clone?: boolean } = {},
): KnowledgeQaRecord[] {
  if (!Array.isArray(entries) || entries.length > maxEntries) {
    throw new Error(`Kho dữ liệu phải có tối đa ${maxEntries} mục.`);
  }

  const ids = new Set<string>();
  const validated: unknown[] = clone ? new Array(entries.length) : entries;
  for (let index = 0; index < entries.length; index += 1) {
    const entry = entries[index] as UnknownRecord | null | undefined;
    const id = typeof entry?.id === 'string' ? entry.id.trim() : '';
    if (!entry || typeof entry !== 'object' || !id || id.length > 120 || ids.has(id)) {
      throw new Error(`Mục dữ liệu ${index + 1} có mã không hợp lệ hoặc bị trùng.`);
    }

    if (
      !Array.isArray(entry.keywords) ||
      entry.keywords.length === 0 ||
      entry.keywords.length > KNOWLEDGE_LIMITS.maxKeywordsPerEntry ||
      entry.keywords.some(
        (keyword: unknown) =>
          typeof keyword !== 'string' ||
          !keyword.trim() ||
          keyword.length > KNOWLEDGE_LIMITS.maxKeywordLength
      )
    ) {
      throw new Error(
        `Mục "${id}" cần từ khóa hợp lệ (tối đa ${KNOWLEDGE_LIMITS.maxKeywordsPerEntry}).`
      );
    }

    if (
      typeof entry.answer !== 'string' ||
      !entry.answer.trim() ||
      entry.answer.length > KNOWLEDGE_LIMITS.maxAnswerLength
    ) {
      throw new Error(
        `Mục "${id}" cần câu trả lời tối đa ${KNOWLEDGE_LIMITS.maxAnswerLength} ký tự.`
      );
    }

    ids.add(id);
    if (clone) validated[index] = { ...entry };
  }
  return validated as KnowledgeQaRecord[];
}

function validateNamedEntries(entries: unknown, requiredFields: readonly string[], collectionName: string) {
  if (!Array.isArray(entries)) {
    throw new Error(`${collectionName} không đúng cấu trúc.`);
  }
  const ids = new Set<unknown>();
  for (const [index, rawEntry] of entries.entries()) {
    const entry = rawEntry as UnknownRecord;
    if (
      !entry ||
      typeof entry !== 'object' ||
      Array.isArray(entry) ||
      requiredFields.some((field) => {
        const value = entry[field];
        return typeof value !== 'string' || !value.trim();
      })
    ) {
      throw new Error(
        `${collectionName} mục ${index + 1} không đúng cấu trúc.`
      );
    }

    if (ids.has(entry.id)) {
      throw new Error(`${collectionName} có mã bị trùng: "${String(entry.id)}".`);
    }
    ids.add(entry.id);
  }
}

function areKeywordArraysEqual(left: unknown, right: unknown) {
  if (left === right) return true;
  if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) {
    return false;
  }
  for (let index = 0; index < left.length; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

function isValidHttpUrl(value: unknown) {
  return typeof value === 'string' && /^https?:\/\//i.test(value);
}

function isValidIsoDateOnly(value: unknown) {
  return (
    typeof value === 'string' &&
    /^\d{4}-\d{2}-\d{2}$/.test(value) &&
    !Number.isNaN(Date.parse(value))
  );
}

function validateLegalSources(legalSources: unknown) {
  validateNamedEntries(
    legalSources,
    ['id', 'title', 'url', 'effectiveDate'],
    'Nguồn pháp lý'
  );
  for (const [index, rawSource] of (legalSources as unknown[]).entries()) {
    const source = rawSource as UnknownRecord;
    if (!isValidHttpUrl(source.url)) {
      throw new Error(`Nguồn pháp lý mục ${index + 1} cần URL HTTP(S) hợp lệ.`);
    }
    if (!isValidIsoDateOnly(source.effectiveDate)) {
      throw new Error(`Nguồn pháp lý mục ${index + 1} có ngày hiệu lực không hợp lệ.`);
    }
  }
}

function validateKnowledgeFilePayload(parsed: unknown, { cloneEntries = true }: { cloneEntries?: boolean } = {}): KnowledgeFilePayload {
  const requiredKeys = ['suggestedQuestions', 'legalSources', 'qaData'];
  if (
    !parsed ||
    typeof parsed !== 'object' ||
    Array.isArray(parsed)
  ) {
    throw new Error(
      'Tệp cần có cùng cấu trúc với demi-knowledge.json.'
    );
  }
  const record = parsed as UnknownRecord;
  if (
    !requiredKeys.every((key) =>
      Object.prototype.hasOwnProperty.call(record, key)
    ) ||
    !Array.isArray(record.suggestedQuestions) ||
    !Array.isArray(record.legalSources) ||
    !Array.isArray(record.qaData)
  ) {
    throw new Error(
      'Tệp cần có cùng cấu trúc với demi-knowledge.json.'
    );
  }

  validateNamedEntries(
    record.suggestedQuestions,
    ['id', 'topic', 'question'],
    'Câu hỏi gợi ý'
  );
  validateLegalSources(record.legalSources);

  return {
    ...record,
    qaData: validateKnowledgeEntries(
      record.qaData,
      KNOWLEDGE_LIMITS.maxFileEntries,
      { clone: cloneEntries },
    ),
  };
}

export function parseKnowledgeFile(jsonText: unknown) {
  if (typeof jsonText !== 'string' || !jsonText.trim()) {
    throw new Error('Tệp JSON rỗng hoặc không có dữ liệu.');
  }
  let parsed;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    throw new Error('Tệp không phải JSON hợp lệ.');
  }

  return validateKnowledgeFilePayload(parsed, { cloneEntries: false });
}

export function parseKnowledgeImport(jsonText: unknown) {
  return parseKnowledgeFile(jsonText).qaData;
}

export function mergeKnowledgeEntries(currentEntries: unknown, incomingEntries: unknown) {
  const merged = new Map(
    validateKnowledgeEntries(currentEntries).map((entry) => [entry.id, entry])
  );

  for (const entry of validateKnowledgeEntries(incomingEntries)) {
    const existing = merged.get(entry.id);
    merged.set(entry.id, existing ? { ...existing, ...entry } : entry);
  }

  return [...merged.values()];
}

export function getKnowledgeOverrides(baseEntries: unknown, importedEntries: unknown) {
  const validatedBase = validateKnowledgeEntries(baseEntries, KNOWLEDGE_LIMITS.maxFileEntries, { clone: false });
  const validatedImported = validateKnowledgeEntries(importedEntries, KNOWLEDGE_LIMITS.maxFileEntries, { clone: false });
  const baseById = new Map<string, KnowledgeQaRecord>();
  for (const entry of validatedBase) {
    baseById.set(entry.id, entry);
  }

  return validatedImported.filter((entry) => {
    const baseEntry = baseById.get(entry.id);
    return (
      !baseEntry ||
      baseEntry.answer !== entry.answer ||
      !areKeywordArraysEqual(baseEntry.keywords, entry.keywords)
    );
  });
}

export function createKnowledgeExport(baseData: unknown, customEntries: unknown): UnknownRecord & { qaData: KnowledgeQaRecord[] } {
  if (!baseData || typeof baseData !== 'object' || Array.isArray(baseData) ||
    !Array.isArray((baseData as UnknownRecord).qaData)) {
    throw new Error('Dữ liệu gốc không có cấu trúc demi-knowledge.json.');
  }

  return {
    ...(baseData as UnknownRecord),
    qaData: mergeKnowledgeEntries((baseData as UnknownRecord).qaData, customEntries),
  } as UnknownRecord & { qaData: KnowledgeQaRecord[] };
}

function isValidChatMessage(item: unknown): item is StoredChatMessage {
  if (!item || typeof item !== 'object' || Array.isArray(item)) return false;
  const record = item as UnknownRecord;
  return Boolean(
    typeof record.id === 'string' &&
    (record.sender === 'user' || record.sender === 'bot') &&
    typeof record.text === 'string'
  );
}

function sanitizeStoredCitations(citations: unknown) {
  if (!Array.isArray(citations)) return undefined;
  const normalized = (citations as unknown[])
    .filter((item): item is UnknownRecord & { question: string } => Boolean(
      item &&
      typeof item === 'object' &&
      !Array.isArray(item) &&
      typeof (item as UnknownRecord).question === 'string'
    ))
    .slice(0, 5)
    .map((item) => ({
      ...(typeof item.id === 'string' && item.id ? { id: item.id } : {}),
      question: item.question,
      ...(typeof item.answer === 'string' ? { answer: sliceTextHeadSafe(item.answer, 400) } : {}),
      ...(typeof item.source === 'string' && item.source ? { source: item.source } : {}),
      ...(typeof item.categoryId === 'string' && item.categoryId ? { categoryId: item.categoryId } : {}),
      ...(Number.isFinite(item.score) ? { score: item.score } : {}),
    }));
  return normalized.length ? normalized : undefined;
}

function serializeChatMetadata(item: UnknownRecord) {
  const citations = sanitizeStoredCitations(item.citations);
  return {
    ...(typeof item.unknownQuestion === 'string' ? { unknownQuestion: item.unknownQuestion } : {}),
    ...(item.knowledgeOrigin === 'user_learning' ? { knowledgeOrigin: 'user_learning' } : {}),
    ...(item.aiMode === 'llm' || item.aiMode === 'knowledge' ? { aiMode: item.aiMode } : {}),
    ...(typeof item.knowledgeSource === 'string' && item.knowledgeSource
      ? { knowledgeSource: item.knowledgeSource }
      : {}),
    ...(Number.isFinite(item.tokensPerSec) && (item.tokensPerSec as number) > 0
      ? { tokensPerSec: item.tokensPerSec }
      : {}),
    ...(Number.isInteger(item.tokenCount) && (item.tokenCount as number) > 0
      ? { tokenCount: item.tokenCount }
      : {}),
    ...(item.stopped ? { stopped: true } : {}),
    ...(citations ? { citations } : {}),
    ...(item.isError ? { isError: true } : {}),
  };
}

/**
 * Tải lịch sử tin nhắn đã lưu từ localStorage (chuẩn hóa trạng thái isStreaming về false).
 */
export function loadChatHistory(customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage) {
    return [];
  }

  try {
    const raw = storage.getItem(CHAT_STORAGE_KEY);
    if (!raw) {
      return [];
    }

    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }

    return parsed
      .filter(isValidChatMessage)
      .map((item) => ({
        id: item.id,
        sender: item.sender,
        text: item.text,
        time: typeof item.time === 'string' ? item.time : '00:00',
        ...serializeChatMetadata(item),
        isStreaming: false,
      }));
  } catch {
    return [];
  }
}

/**
 * Lưu danh sách tin nhắn vào localStorage.
 */
export function saveChatHistory(messages: unknown, customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage || !Array.isArray(messages) ||
    !canReplaceStoredValue(storage, CHAT_STORAGE_KEY, (value: unknown) =>
      Array.isArray(value) && value.every(isValidChatMessage)
    )) return false;

  try {
    const serializable = messages.map((msg) => ({
      id: msg.id,
      sender: msg.sender,
      text: msg.text,
      time: msg.time,
      ...serializeChatMetadata(msg),
    }));
    storage.setItem(CHAT_STORAGE_KEY, JSON.stringify(serializable));
    return true;
  } catch {
    return false;
  }
}

/**
 * Xóa toàn bộ lịch sử trò chuyện khỏi localStorage.
 */
export function clearChatHistory(customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage) {
    return false;
  }

  try {
    storage.removeItem(CHAT_STORAGE_KEY);
    return true;
  } catch {
    return false;
  }
}

export const LEARNED_KEY = 'custom_learned';
export const UNKNOWN_QUESTIONS_KEY = 'custom_unknown_questions';
const LEARNING_HISTORY_KEY = 'custom_learning_history';
export const LEARNING_SETTINGS_KEY = 'custom_learning_settings';
const BACKUP_FORMAT = 'demi-backup';
const BACKUP_SCHEMA_VERSION = 2;

const ACTIVE_LOCAL_STORAGE_KEYS = [
  CHAT_STORAGE_KEY,
  UNKNOWN_QUESTIONS_KEY,
  LEARNING_HISTORY_KEY,
  LEARNING_SETTINGS_KEY,
];

export const DEPRECATED_KNOWLEDGE_STORAGE_KEYS = [
  CUSTOM_KNOWLEDGE_KEY,
  CUSTOM_KNOWLEDGE_BASE_KEY,
  LEARNED_KEY,
];

const BACKUP_STORAGE_KEYS = [
  CHAT_STORAGE_KEY,
  CUSTOM_KNOWLEDGE_KEY,
  CUSTOM_KNOWLEDGE_BASE_KEY,
  LEARNED_KEY,
  UNKNOWN_QUESTIONS_KEY,
  LEARNING_HISTORY_KEY,
  LEARNING_SETTINGS_KEY,
];

const MAX_UNKNOWN_QUESTIONS = 1000;
const MAX_LEARNING_HISTORY = 100;
const MAX_RESTORABLE_SNAPSHOTS = 10;
const MAX_LEARNED_ENTRIES = 1000000;
const MAX_KNOWLEDGE_HISTORY_RECORDS = 1000000;

function safeRead(storage: StorageLike | null | undefined, key: string, fallback: unknown): unknown {
  try { const raw = storage?.getItem(key); return raw ? JSON.parse(raw) : fallback; }
  catch { return fallback; }
}
function safeWrite(storage: StorageLike | null | undefined, key: string, value: unknown) {
  try { if (!storage) return false; storage.setItem(key, JSON.stringify(value)); return true; }
  catch { return false; }
}
function rollbackStorageWrites(storage: StorageLike, previous: Map<string, string | null> | null | undefined) {
  try {
    previous?.forEach((value, key) => {
      if (value === null) storage.removeItem(key);
      else storage.setItem(key, value);
    });
  } catch {
    // Best-effort rollback if storage remains unavailable.
  }
}
function writeStorageAtomically(
  storage: StorageLike,
  writes: Map<string, string | null>,
  { previous, onError }: { previous?: Map<string, string | null> | null; onError?: (error: unknown) => void } = {},
) {
  try {
    previous ??= new Map([...writes.keys()].map((key) => [key, storage.getItem(key)]));
    writes.forEach((value, key) => {
      if (value === null) storage.removeItem(key);
      else storage.setItem(key, value);
    });
    return true;
  } catch (error) {
    rollbackStorageWrites(storage, previous);
    onError?.(error);
    return false;
  }
}
function canReplaceStoredValue(storage: StorageLike | null | undefined, key: string, validator: (value: unknown) => unknown) {
  try {
    const raw = storage?.getItem(key);
    if (raw === null || raw === undefined) return true;
    return Boolean(validator(JSON.parse(raw)));
  } catch {
    return false;
  }
}
function validateLearnedEntries(entries: unknown): UnknownRecord[] | null {
  if (!Array.isArray(entries) || entries.length > MAX_LEARNED_ENTRIES) return null;
  const ids = new Set<unknown>();

  for (const item of entries as unknown[]) {
    const record = item as UnknownRecord | null | undefined;
    const invalidKeywords = record?.keywords !== undefined &&
      (!Array.isArray(record.keywords) ||
        record.keywords.length > KNOWLEDGE_LIMITS.maxKeywordsPerEntry ||
        record.keywords.some((word: unknown) => typeof word !== 'string' || !word.trim()));

    if (!record || typeof record !== 'object' ||
      typeof record.id !== 'string' || !record.id.trim() || ids.has(record.id) ||
      typeof record.question !== 'string' || !record.question.trim() || record.question.length > KNOWLEDGE_LIMITS.maxQuestionLength ||
      typeof record.answer !== 'string' || !record.answer.trim() || record.answer.length > KNOWLEDGE_LIMITS.maxAnswerLength ||
      (record.status !== undefined && record.status !== 'approved') ||
      (record.source !== undefined && typeof record.source !== 'string') ||
      (record.createdAt !== undefined && (typeof record.createdAt !== 'string' || Number.isNaN(Date.parse(record.createdAt)))) ||
      (record.updatedAt !== undefined && (typeof record.updatedAt !== 'string' || Number.isNaN(Date.parse(record.updatedAt)))) ||
      invalidKeywords) return null;

    ids.add(record.id);
  }

  return (entries as unknown[]).map((item) => {
    const record = item as UnknownRecord;
    return {
      ...record,
      keywords: Array.isArray(record.keywords)
        ? [...new Set((record.keywords as unknown[]).map((word) => (word as string).trim()))]
        : [],
    };
  });
}

function validateUnknownQuestions(items: unknown): UnknownQuestionRecord[] | null {
  if (!Array.isArray(items) || items.length > MAX_UNKNOWN_QUESTIONS) return null;
  if ((items as unknown[]).some((item) => {
    const record = item as UnknownRecord | null;
    return !record || typeof record !== 'object' || typeof record.question !== 'string' ||
      !record.question.trim() || (record.createdAt !== undefined && typeof record.createdAt !== 'string');
  })) return null;
  return items as UnknownQuestionRecord[];
}
function validateLearningHistory(items: unknown): LearningHistoryRecord[] | null {
  if (!Array.isArray(items) || items.length > MAX_LEARNING_HISTORY) return null;
  if ((items as unknown[]).some((item) => {
    const record = item as UnknownRecord | null;
    return !record || typeof record !== 'object' || typeof record.action !== 'string';
  })) return null;
  return items as LearningHistoryRecord[];
}
export function purgeDeprecatedKnowledgeLocalStorage(customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage) return 0;
  let removed = 0;
  for (const key of DEPRECATED_KNOWLEDGE_STORAGE_KEYS) {
    try {
      if (storage.getItem(key) !== null) {
        storage.removeItem(key);
        removed += 1;
      }
    } catch {
      // Ignore inaccessible storage keys during cleanup.
    }
  }
  return removed;
}

export function recordUnknownQuestion(question: unknown, customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage || typeof question !== 'string' || !question.trim() ||
    !canReplaceStoredValue(storage, UNKNOWN_QUESTIONS_KEY, validateUnknownQuestions)) return false;
  const items = validateUnknownQuestions(safeRead(storage, UNKNOWN_QUESTIONS_KEY, []));
  if (!items) return false;
  if (items.some((item) => areQuestionsEquivalent(item.question, question))) return true;
  return safeWrite(storage, UNKNOWN_QUESTIONS_KEY, [
    { question: question.trim(), createdAt: new Date().toISOString() }, ...items,
  ].slice(0, MAX_UNKNOWN_QUESTIONS));
}
export function loadUnknownQuestions(customStorage?: StorageLike | null) {
  return validateUnknownQuestions(safeRead(resolveStorage(customStorage), UNKNOWN_QUESTIONS_KEY, [])) || [];
}
export function loadLearningHistory(customStorage?: StorageLike | null) {
  const value = safeRead(resolveStorage(customStorage), LEARNING_HISTORY_KEY, []);
  return validateLearningHistory(value) || [];
}
export function recordLearningHistory(event: UnknownRecord, customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage || !event || typeof event.action !== 'string' ||
    !canReplaceStoredValue(storage, LEARNING_HISTORY_KEY, validateLearningHistory)) return false;
  const history: UnknownRecord[] = [
    { ...event, at: new Date().toISOString() },
    ...loadLearningHistory(storage),
  ].slice(0, MAX_LEARNING_HISTORY);
  let snapshotsKept = 0;
  const boundedHistory = history.map((item) => {
    if (!item.before) return item;
    snapshotsKept += 1;
    if (snapshotsKept <= MAX_RESTORABLE_SNAPSHOTS) return item;
    const { before, ...withoutSnapshot } = item;
    return withoutSnapshot;
  });
  return safeWrite(storage, LEARNING_HISTORY_KEY, boundedHistory);
}

export function deleteLearningHistoryEntry(index: unknown, customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  const history = loadLearningHistory(storage);
  if (!storage || typeof index !== 'number' || !Number.isInteger(index) || index < 0 || index >= history.length ||
    !canReplaceStoredValue(storage, LEARNING_HISTORY_KEY, validateLearningHistory)) return false;
  history.splice(index, 1);
  return safeWrite(storage, LEARNING_HISTORY_KEY, history);
}

export function clearLearningHistory(customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage || !canReplaceStoredValue(storage, LEARNING_HISTORY_KEY, validateLearningHistory)) return false;
  return safeWrite(storage, LEARNING_HISTORY_KEY, []);
}
export function clearUnknownQuestions(customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  if (!storage) return false;
  return writeStorageAtomically(storage, new Map([
    [UNKNOWN_QUESTIONS_KEY, null],
  ]));
}
export function loadLearningSettings(customStorage?: StorageLike | null): LearningSettingsRecord {
  const value = safeRead(resolveStorage(customStorage), LEARNING_SETTINGS_KEY, {});
  return value && typeof value === 'object' && !Array.isArray(value) ? value as LearningSettingsRecord : {};
}
export function saveLearningSettings(settings: unknown, customStorage?: StorageLike | null) {
  const storage = resolveStorage(customStorage);
  const validExisting = (value: unknown) => value && typeof value === 'object' && !Array.isArray(value);
  const validCount = (settings as LearningSettingsRecord | null)?.learningCount === undefined ||
    (Number.isSafeInteger((settings as LearningSettingsRecord).learningCount) &&
      ((settings as LearningSettingsRecord).learningCount as number) >= 0);
  return Boolean(storage && settings && typeof settings === 'object' &&
    !Array.isArray(settings) && validCount &&
    canReplaceStoredValue(storage, LEARNING_SETTINGS_KEY, validExisting) &&
    safeWrite(storage, LEARNING_SETTINGS_KEY, settings));
}
export function createLearningSnapshot(customStorage?: StorageLike | null) {
  const history = loadLearningHistory(customStorage).map(({ before, ...event }) => event);
  return { learned: [], unknown: loadUnknownQuestions(customStorage), history };
}
export function validateLearningRestoreSnapshot(snapshot: unknown) {
  if (!snapshot || typeof snapshot !== 'object' || Array.isArray(snapshot)) return false;
  const record = snapshot as UnknownRecord;
  return Boolean(
    validateLearnedEntries(record.learned) &&
    validateUnknownQuestions(record.unknown) &&
    validateLearningHistory(record.history)
  );
}
export function restoreLearningSnapshot(snapshot: unknown, customStorage?: StorageLike | null) {
  if (!validateLearningRestoreSnapshot(snapshot)) return false;
  const record = snapshot as { unknown: unknown; history: unknown };
  const storage = resolveStorage(customStorage);
  if (!storage) return false;
  const values = new Map<string, string | null>([
    [UNKNOWN_QUESTIONS_KEY, JSON.stringify(record.unknown)],
    [LEARNING_HISTORY_KEY, JSON.stringify(record.history)],
  ]);
  return writeStorageAtomically(storage, values);
}

function validateBackupPayload(payload: unknown): ValidatedBackupPayload {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload) ||
    (payload as UnknownRecord).format !== BACKUP_FORMAT ||
    ![1, BACKUP_SCHEMA_VERSION].includes((payload as UnknownRecord).schemaVersion as number)) {
    throw new Error('Định dạng hoặc phiên bản backup Demi không được hỗ trợ.');
  }
  const source = payload as UnknownRecord;
  if (!source.bundledKnowledge || typeof source.bundledKnowledge !== 'object') {
    throw new Error('Backup thiếu dữ liệu kiến thức gốc.');
  }
  const bundledKnowledge = validateKnowledgeFilePayload(source.bundledKnowledge, { cloneEntries: false });
  if (!source.storage || typeof source.storage !== 'object' || Array.isArray(source.storage)) {
    throw new Error('Backup thiếu vùng dữ liệu cá nhân.');
  }

  const storageSource = source.storage as UnknownRecord;
  const storage: BackupStoragePayload = {};
  for (const key of BACKUP_STORAGE_KEYS) {
    if (!Object.prototype.hasOwnProperty.call(storageSource, key)) {
      throw new Error(`Backup thiếu trường lưu trữ: ${key}.`);
    }
    const value = storageSource[key];
    if (value === null) {
      storage[key] = null;
      continue;
    }
    let valid;
    switch (key) {
      case CHAT_STORAGE_KEY:
        valid = Array.isArray(value) && value.every(isValidChatMessage);
        break;
      case CUSTOM_KNOWLEDGE_KEY:
        valid = Boolean(validateKnowledgeEntries(value, KNOWLEDGE_LIMITS.maxCustomEntries, { clone: false }));
        break;
      case CUSTOM_KNOWLEDGE_BASE_KEY:
        valid = typeof value === 'string';
        break;
      case LEARNED_KEY:
        valid = Boolean(validateLearnedEntries(value));
        break;
      case UNKNOWN_QUESTIONS_KEY:
        valid = Boolean(validateUnknownQuestions(value));
        break;
      case LEARNING_HISTORY_KEY:
        valid = Boolean(validateLearningHistory(value));
        break;
      case LEARNING_SETTINGS_KEY: {
        const settingsValue = value as UnknownRecord | null;
        valid = Boolean(value && typeof value === 'object' && !Array.isArray(value) &&
          (settingsValue?.learningCount === undefined ||
            (Number.isSafeInteger(settingsValue?.learningCount) && (settingsValue?.learningCount as number) >= 0)));
        break;
      }
      default:
        valid = false;
    }
    if (!valid) throw new Error(`Dữ liệu backup không hợp lệ tại trường ${key}.`);
    storage[key] = value;
  }

  const rawHistory = (source.knowledgeHistory ?? { versions: [], reviews: [] }) as UnknownRecord;
  const rawVersions = rawHistory.versions;
  const rawReviews = rawHistory.reviews;
  const validVersions = Array.isArray(rawVersions) &&
    rawVersions.length <= MAX_KNOWLEDGE_HISTORY_RECORDS &&
    rawVersions.every(isValidVersionRecord);
  const validReviews = Array.isArray(rawReviews) &&
    rawReviews.length <= MAX_KNOWLEDGE_HISTORY_RECORDS &&
    rawReviews.every(isValidReviewProposal);
  if (!rawHistory || typeof rawHistory !== 'object' ||
    !validVersions || !validReviews) {
    throw new Error('Dữ liệu lịch sử kiến thức trong backup không hợp lệ.');
  }

  return {
    format: BACKUP_FORMAT,
    schemaVersion: BACKUP_SCHEMA_VERSION,
    app: 'Demi',
    exportedAt: typeof source.exportedAt === 'string' ? source.exportedAt : '',
    bundledKnowledge,
    storage,
    knowledgeHistory: {
      versions: rawVersions as unknown[],
      reviews: rawReviews as unknown[],
    },
  };
}

function sanitizeBaseNamedCollection(
  items: unknown,
  validator: (list: unknown) => void,
  isValidItem: (item: unknown, seenIds: Set<string>) => boolean,
) {
  if (!Array.isArray(items)) {
    return { items: [] as unknown[], changed: true, dropped: 1 };
  }
  try {
    validator(items);
    return { items, changed: false, dropped: 0 };
  } catch {
    const validItems: unknown[] = [];
    const seenIds = new Set<string>();
    let dropped = 0;
    for (const item of items as unknown[]) {
      if (!isValidItem(item, seenIds)) {
        dropped += 1;
        continue;
      }
      seenIds.add(((item as UnknownRecord).id as string).trim());
      validItems.push(item);
    }
    return { items: validItems, changed: dropped > 0, dropped };
  }
}

function isValidBaseSuggestedQuestion(item: unknown, seenIds: Set<string>) {
  if (!item || typeof item !== 'object' || Array.isArray(item)) return false;
  const record = item as UnknownRecord;
  return Boolean(
    typeof record.id === 'string' &&
    record.id.trim() &&
    !seenIds.has(record.id.trim()) &&
    typeof record.topic === 'string' &&
    record.topic.trim() &&
    typeof record.question === 'string' &&
    record.question.trim()
  );
}

function isValidBaseLegalSource(item: unknown, seenIds: Set<string>) {
  if (!item || typeof item !== 'object' || Array.isArray(item)) return false;
  const record = item as UnknownRecord;
  return Boolean(
    typeof record.id === 'string' &&
    record.id.trim() &&
    !seenIds.has(record.id.trim()) &&
    typeof record.title === 'string' &&
    record.title.trim() &&
    isValidHttpUrl(record.url) &&
    isValidIsoDateOnly(record.effectiveDate)
  );
}

function sanitizeBaseQaArray(rawList: unknown, maxEntries: number) {
  if (!Array.isArray(rawList)) {
    return { entries: [], changed: true, dropped: 1, normalized: 0 };
  }
  try {
    validateKnowledgeEntries(rawList, maxEntries, { clone: false });
    return { entries: rawList, changed: false, dropped: 0, normalized: 0 };
  } catch {
    // Fall through to normalize salvageable items and drop corrupted records.
  }
  const collectWarnings: string[] = [];
  const sanitized = normalizeBackupCustomEntries(rawList, collectWarnings) ?? [];
  const dropped = Math.max(0, rawList.length - sanitized.length);
  const normalized = collectWarnings.some((msg) => msg.includes('chuẩn hóa')) ? sanitized.length : 0;
  return {
    entries: sanitized,
    changed: true,
    dropped,
    normalized,
  };
}

function sanitizeBaseKnowledgeContainer(parsed: unknown, warnings: string[]) {
  if (Array.isArray(parsed)) {
    const result = sanitizeBaseQaArray(parsed, KNOWLEDGE_LIMITS.maxFileEntries);
    if (result.changed) {
      if (result.dropped > 0) {
        warnings.push(`đã lọc bỏ ${result.dropped} bản ghi lỗi trong ${CUSTOM_KNOWLEDGE_BASE_KEY}`);
      } else {
        warnings.push(`đã chuẩn hóa bản ghi cũ trong ${CUSTOM_KNOWLEDGE_BASE_KEY}`);
      }
      return { sanitized: result.entries, modified: true };
    }
    return { sanitized: parsed, modified: false };
  }

  if (!parsed || typeof parsed !== 'object') {
    return { sanitized: parsed, modified: false };
  }
  const source = parsed as UnknownRecord;

  const hasQaData = Object.prototype.hasOwnProperty.call(source, 'qaData');
  const hasSuggested = Object.prototype.hasOwnProperty.call(source, 'suggestedQuestions');
  const hasLegalSources = Object.prototype.hasOwnProperty.call(source, 'legalSources');
  if (!hasQaData && !hasSuggested && !hasLegalSources) {
    return { sanitized: parsed, modified: false };
  }

  let modified = false;
  let totalDropped = 0;
  let totalNormalized = 0;
  const next: UnknownRecord = { ...source };

  if (hasQaData) {
    const qaResult = sanitizeBaseQaArray(source.qaData, KNOWLEDGE_LIMITS.maxFileEntries);
    if (qaResult.changed) {
      next.qaData = qaResult.entries;
      modified = true;
      totalDropped += qaResult.dropped;
      totalNormalized += qaResult.normalized;
    }
  }

  if (hasSuggested) {
    const suggestedResult = sanitizeBaseNamedCollection(
      source.suggestedQuestions,
      (list: unknown) => validateNamedEntries(list, ['id', 'topic', 'question'], 'Câu hỏi gợi ý'),
      isValidBaseSuggestedQuestion
    );
    if (suggestedResult.changed) {
      next.suggestedQuestions = suggestedResult.items;
      modified = true;
      totalDropped += suggestedResult.dropped;
    }
  }

  if (hasLegalSources) {
    const legalResult = sanitizeBaseNamedCollection(
      source.legalSources,
      validateLegalSources,
      isValidBaseLegalSource
    );
    if (legalResult.changed) {
      next.legalSources = legalResult.items;
      modified = true;
      totalDropped += legalResult.dropped;
    }
  }

  if (modified) {
    if (totalDropped > 0) {
      warnings.push(`đã lọc bỏ ${totalDropped} bản ghi lỗi trong ${CUSTOM_KNOWLEDGE_BASE_KEY}`);
    } else if (totalNormalized > 0) {
      warnings.push(`đã chuẩn hóa bản ghi cũ trong ${CUSTOM_KNOWLEDGE_BASE_KEY}`);
    } else {
      warnings.push(`đã chuẩn hóa cấu trúc dữ liệu trong ${CUSTOM_KNOWLEDGE_BASE_KEY}`);
    }
    return { sanitized: next, modified: true };
  }

  return { sanitized: parsed, modified: false };
}

function readBackupStorageValue(target: StorageLike, key: string, storageOverrides: UnknownRecord, warnings: string[]) {
  if (Object.prototype.hasOwnProperty.call(storageOverrides, key)) {
    return storageOverrides[key];
  }
  if (DEPRECATED_KNOWLEDGE_STORAGE_KEYS.includes(key)) {
    // Live custom/learned/base mirrors are no longer read from localStorage.
    return null;
  }
  let raw;
  try {
    raw = target.getItem(key);
  } catch {
    warnings.push(`không thể đọc trường ${key}`);
    return null;
  }
  if (raw === null || raw === undefined) return null;

  try {
    return JSON.parse(raw);
  } catch {
    warnings.push(`đã bỏ qua dữ liệu JSON lỗi tại ${key}`);
    return key === LEARNING_SETTINGS_KEY ? {} : [];
  }
}

function normalizeBackupBaseSignature(value: unknown, warnings: string[]) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
      try {
        const parsed = JSON.parse(value);
        if (parsed === null) return null;
        if (typeof parsed === 'object') {
          const { sanitized, modified } = sanitizeBaseKnowledgeContainer(parsed, warnings);
          return modified ? JSON.stringify(sanitized) : value;
        }
      } catch {
        warnings.push(`đã phát hiện chuỗi JSON không hợp lệ tại ${CUSTOM_KNOWLEDGE_BASE_KEY} và giữ nguyên dạng chuỗi`);
        return value;
      }
    }
    return value;
  }
  if (typeof value === 'object') {
    const { sanitized } = sanitizeBaseKnowledgeContainer(value, warnings);
    warnings.push(`đã chuyển ${CUSTOM_KNOWLEDGE_BASE_KEY} về chuỗi JSON chuẩn`);
    return JSON.stringify(sanitized);
  }
  warnings.push(`đã chuyển ${CUSTOM_KNOWLEDGE_BASE_KEY} về chuỗi`);
  return String(value);
}


function normalizeBackupChatMessages(value: unknown, warnings: string[]) {
  if (value === null || value === undefined) return null;
  if (!Array.isArray(value)) {
    warnings.push(`đã đặt lại ${CHAT_STORAGE_KEY} do sai định dạng`);
    return [];
  }
  if (value.every(isValidChatMessage)) return value;

  const validMessages = [];
  let dropped = 0;
  for (const item of value) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      dropped += 1;
      continue;
    }
    const id = typeof item.id === 'string'
      ? item.id
      : (typeof item.id === 'number' && Number.isFinite(item.id) ? String(item.id) : null);
    if (!id || (item.sender !== 'user' && item.sender !== 'bot') || typeof item.text !== 'string') {
      dropped += 1;
      continue;
    }
    validMessages.push(id === item.id ? item : { ...item, id });
  }
  if (dropped > 0) {
    warnings.push(`đã lọc ${dropped} tin nhắn hội thoại không hợp lệ`);
  }
  return validMessages;
}

function normalizeBackupCustomEntries(value: unknown, warnings: string[]) {
  if (value === null || value === undefined) return null;
  if (!Array.isArray(value)) {
    warnings.push(`đã đặt lại ${CUSTOM_KNOWLEDGE_KEY} do sai định dạng`);
    return [];
  }
  try {
    validateKnowledgeEntries(value, KNOWLEDGE_LIMITS.maxCustomEntries, { clone: false });
    return value;
  } catch {
    // Fall through to normalize legacy custom entries and drop corrupted items.
  }

  const normalized = [];
  const seenIds = new Set();
  let normalizedCount = 0;
  let droppedCount = Math.max(0, value.length - KNOWLEDGE_LIMITS.maxCustomEntries);
  const limit = Math.min(value.length, KNOWLEDGE_LIMITS.maxCustomEntries);

  for (let index = 0; index < limit; index += 1) {
    const entry = value[index];
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
      droppedCount += 1;
      continue;
    }
    const rawId = typeof entry.id === 'string'
      ? entry.id.trim()
      : (typeof entry.id === 'number' && Number.isFinite(entry.id) ? String(entry.id) : '');
    if (!rawId || rawId.length > 120 || seenIds.has(rawId)) {
      droppedCount += 1;
      continue;
    }
    const rawAnswer = typeof entry.answer === 'string' && entry.answer.trim()
      ? entry.answer.trim()
      : (typeof entry.content === 'string' ? entry.content.trim() : '');
    if (!rawAnswer) {
      droppedCount += 1;
      continue;
    }
    const answer = rawAnswer.length > KNOWLEDGE_LIMITS.maxAnswerLength
      ? sliceTextHeadSafe(rawAnswer, KNOWLEDGE_LIMITS.maxAnswerLength).trim()
      : rawAnswer;
    if (!answer) {
      droppedCount += 1;
      continue;
    }

    const candidateKeywords = Array.isArray(entry.keywords) && entry.keywords.length
      ? entry.keywords
      : [
          ...(Array.isArray(entry.aliases) ? entry.aliases : []),
          ...(typeof entry.question === 'string' && entry.question.trim() ? [entry.question.trim()] : []),
          ...(typeof entry.title === 'string' && entry.title.trim() ? [entry.title.trim()] : []),
          ...extractKeywords(answer).slice(0, 10),
        ];
    const keywords = normalizeRecordKeywords(candidateKeywords, { truncateLong: true });
    if (!keywords.length) {
      droppedCount += 1;
      continue;
    }

    const nextEntry = { ...entry, id: rawId, keywords, answer };
    if ((typeof nextEntry.categoryId !== 'string' || !nextEntry.categoryId.trim()) &&
      typeof entry.category === 'string' && entry.category.trim()) {
      nextEntry.categoryId = entry.category.trim();
    }
    if (
      rawId !== entry.id ||
      answer !== entry.answer ||
      !areKeywordArraysEqual(keywords, entry.keywords) ||
      nextEntry.categoryId !== entry.categoryId
    ) {
      normalizedCount += 1;
    }
    seenIds.add(rawId);
    normalized.push(nextEntry);
  }

  if (normalizedCount > 0) {
    warnings.push(`đã chuẩn hóa ${normalizedCount} mục kho tùy chỉnh cũ`);
  }
  if (droppedCount > 0) {
    warnings.push(`đã bỏ qua ${droppedCount} mục kho tùy chỉnh bị hỏng`);
  }
  return normalized;
}

function normalizeBackupLearnedEntries(value: unknown, warnings: string[]) {
  if (value === null || value === undefined) return null;
  if (!Array.isArray(value)) {
    warnings.push(`đã đặt lại ${LEARNED_KEY} do sai định dạng`);
    return [];
  }
  const validatedDirect = validateLearnedEntries(value);
  if (validatedDirect) return value;

  const normalized = [];
  const seenIds = new Set();
  let normalizedCount = 0;
  let droppedCount = Math.max(0, value.length - MAX_LEARNED_ENTRIES);
  const limit = Math.min(value.length, MAX_LEARNED_ENTRIES);

  for (let index = 0; index < limit; index += 1) {
    const entry = value[index];
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
      droppedCount += 1;
      continue;
    }
    const rawId = typeof entry.id === 'string'
      ? entry.id.trim()
      : (typeof entry.id === 'number' && Number.isFinite(entry.id) ? String(entry.id) : '');
    if (!rawId || seenIds.has(rawId)) {
      droppedCount += 1;
      continue;
    }
    const rawQuestion = typeof entry.question === 'string' && entry.question.trim()
      ? entry.question.trim()
      : (typeof entry.title === 'string' && entry.title.trim()
        ? entry.title.trim()
        : (Array.isArray(entry.keywords)
          ? entry.keywords.filter((word: unknown) => typeof word === 'string' && word.trim()).join(' ').trim()
          : ''));
    const rawAnswer = typeof entry.answer === 'string' && entry.answer.trim()
      ? entry.answer.trim()
      : (typeof entry.content === 'string' ? entry.content.trim() : '');
    if (!rawQuestion || !rawAnswer) {
      droppedCount += 1;
      continue;
    }

    const question = rawQuestion.length > KNOWLEDGE_LIMITS.maxQuestionLength
      ? sliceTextHeadSafe(rawQuestion, KNOWLEDGE_LIMITS.maxQuestionLength).trim()
      : rawQuestion;
    const answer = rawAnswer.length > KNOWLEDGE_LIMITS.maxAnswerLength
      ? sliceTextHeadSafe(rawAnswer, KNOWLEDGE_LIMITS.maxAnswerLength).trim()
      : rawAnswer;
    if (!question || !answer) {
      droppedCount += 1;
      continue;
    }

    const nextEntry = { ...entry, id: rawId, question, answer };
    let modified = rawId !== entry.id || question !== entry.question || answer !== entry.answer;

    if (nextEntry.status === 'published') {
      nextEntry.status = 'approved';
      modified = true;
    } else if (nextEntry.status !== undefined && nextEntry.status !== 'approved') {
      if (typeof nextEntry.status !== 'string' || !nextEntry.status.trim()) {
        delete nextEntry.status;
        modified = true;
      } else {
        droppedCount += 1;
        continue;
      }
    }

    if (nextEntry.source !== undefined && typeof nextEntry.source !== 'string') {
      delete nextEntry.source;
      modified = true;
    }

    for (const dateField of ['createdAt', 'updatedAt']) {
      const rawDate = nextEntry[dateField];
      if (rawDate === undefined) continue;
      if (typeof rawDate === 'number' && Number.isFinite(rawDate)) {
        nextEntry[dateField] = new Date(rawDate).toISOString();
        modified = true;
      } else if (typeof rawDate !== 'string' || Number.isNaN(Date.parse(rawDate))) {
        delete nextEntry[dateField];
        modified = true;
      }
    }

    if (nextEntry.keywords !== undefined) {
      const normalizedKeywords = Array.isArray(nextEntry.keywords)
        ? normalizeRecordKeywords(nextEntry.keywords, { truncateLong: true })
        : [];
      if (!areKeywordArraysEqual(normalizedKeywords, entry.keywords)) {
        modified = true;
      }
      nextEntry.keywords = normalizedKeywords;
    }

    if ((typeof nextEntry.categoryId !== 'string' || !nextEntry.categoryId.trim()) &&
      typeof entry.category === 'string' && entry.category.trim()) {
      nextEntry.categoryId = entry.category.trim();
      modified = true;
    }

    if (modified) normalizedCount += 1;
    seenIds.add(rawId);
    normalized.push(nextEntry);
  }

  if (normalizedCount > 0) {
    warnings.push(`đã chuẩn hóa ${normalizedCount} mục kiến thức đã học cũ`);
  }
  if (droppedCount > 0) {
    warnings.push(`đã bỏ qua ${droppedCount} mục kiến thức đã học không hợp lệ`);
  }
  return normalized;
}

function normalizeBackupUnknownQuestions(value: unknown, warnings: string[]) {
  if (value === null || value === undefined) return null;
  if (!Array.isArray(value)) {
    warnings.push(`đã đặt lại ${UNKNOWN_QUESTIONS_KEY} do sai định dạng`);
    return [];
  }
  if (validateUnknownQuestions(value)) return value;

  const normalized = [];
  let droppedCount = Math.max(0, value.length - MAX_UNKNOWN_QUESTIONS);
  let normalizedCount = 0;
  const limit = Math.min(value.length, MAX_UNKNOWN_QUESTIONS);
  for (let index = 0; index < limit; index += 1) {
    const item = value[index];
    if (!item || typeof item !== 'object' || Array.isArray(item) ||
      typeof item.question !== 'string' || !item.question.trim()) {
      droppedCount += 1;
      continue;
    }
    if (item.createdAt !== undefined && typeof item.createdAt !== 'string') {
      const copy = { ...item };
      if (typeof item.createdAt === 'number' && Number.isFinite(item.createdAt)) {
        copy.createdAt = new Date(item.createdAt).toISOString();
      } else {
        delete copy.createdAt;
      }
      normalizedCount += 1;
      normalized.push(copy);
    } else {
      normalized.push(item);
    }
  }
  if (normalizedCount > 0) {
    warnings.push(`đã chuẩn hóa ${normalizedCount} câu hỏi chưa biết`);
  }
  if (droppedCount > 0) {
    warnings.push(`đã bỏ qua ${droppedCount} câu hỏi chưa biết bị hỏng`);
  }
  return normalized;
}

function normalizeBackupLearningHistory(value: unknown, warnings: string[]) {
  if (value === null || value === undefined) return null;
  if (!Array.isArray(value)) {
    warnings.push(`đã đặt lại ${LEARNING_HISTORY_KEY} do sai định dạng`);
    return [];
  }
  if (validateLearningHistory(value)) return value;

  const filtered = value
    .filter((item) => item && typeof item === 'object' && !Array.isArray(item) && typeof item.action === 'string')
    .slice(0, MAX_LEARNING_HISTORY);
  const dropped = value.length - filtered.length;
  if (dropped > 0) {
    warnings.push(`đã bỏ qua ${dropped} mục lịch sử học bị hỏng`);
  }
  return filtered;
}

function normalizeBackupLearningSettings(value: unknown, warnings: string[]) {
  if (value === null || value === undefined) return null;
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    warnings.push(`đã đặt lại ${LEARNING_SETTINGS_KEY} do sai định dạng`);
    return {};
  }
  const record = value as UnknownRecord;
  if (record.learningCount === undefined ||
    (Number.isSafeInteger(record.learningCount) && (record.learningCount as number) >= 0)) {
    return value;
  }
  const copy: UnknownRecord = { ...record };
  const parsedCount = Number(record.learningCount);
  if (Number.isSafeInteger(parsedCount) && parsedCount >= 0) {
    copy.learningCount = parsedCount;
  } else {
    delete copy.learningCount;
  }
  warnings.push(`đã chuẩn hóa bộ đếm trong ${LEARNING_SETTINGS_KEY}`);
  return copy;
}

function normalizeBackupKnowledgeHistory(knowledgeHistory: unknown, warnings: string[]) {
  if (!knowledgeHistory || typeof knowledgeHistory !== 'object' || Array.isArray(knowledgeHistory)) {
    warnings.push('đã đặt lại lịch sử phiên bản/rà soát do sai định dạng');
    return { versions: [] as unknown[], reviews: [] as unknown[] };
  }
  const record = knowledgeHistory as UnknownRecord;
  const rawVersions = Array.isArray(record.versions) ? record.versions : [];
  const rawReviews = Array.isArray(record.reviews) ? record.reviews : [];
  if (!Array.isArray(record.versions) || !Array.isArray(record.reviews)) {
    warnings.push('đã đặt lại phần lịch sử kiến thức thiếu danh sách');
  }
  const versions = (rawVersions as unknown[])
    .filter(isValidVersionRecord)
    .slice(0, MAX_KNOWLEDGE_HISTORY_RECORDS);
  const reviews = (rawReviews as unknown[])
    .filter(isValidReviewProposal)
    .slice(0, MAX_KNOWLEDGE_HISTORY_RECORDS);
  const droppedVersions = rawVersions.length - versions.length;
  const droppedReviews = rawReviews.length - reviews.length;
  if (droppedVersions > 0) {
    warnings.push(`đã bỏ qua ${droppedVersions} bản ghi lịch sử phiên bản không hợp lệ`);
  }
  if (droppedReviews > 0) {
    warnings.push(`đã bỏ qua ${droppedReviews} đề xuất rà soát không hợp lệ`);
  }
  return { versions, reviews };
}

/**
 * @param {{ versions: Record<string, unknown>[], reviews: Record<string, unknown>[] }} [knowledgeHistory]
 * @param {{ onWarning?: (warning: string) => void }} [options]
 */
export function createFullBackup(
  bundledKnowledge: unknown,
  customStorage?: StorageLike | null,
  storageOverrides: UnknownRecord = {},
  knowledgeHistory: unknown = { versions: [], reviews: [] },
  options: BackupWarningOptions = {}
) {
  const target = resolveStorage(customStorage);
  if (!target) throw new Error('Không thể truy cập bộ nhớ trình duyệt để tạo backup.');
  const overrideKeys = Object.keys(storageOverrides);
  for (const key of overrideKeys) {
    if (!BACKUP_STORAGE_KEYS.includes(key)) {
      throw new Error(`Trường backup không được hỗ trợ: ${key}.`);
    }
  }

  const warnings: string[] = [];
  const storage: BackupStoragePayload = {};
  for (const key of BACKUP_STORAGE_KEYS) {
    const rawValue = readBackupStorageValue(target, key, storageOverrides, warnings);
    switch (key) {
      case CHAT_STORAGE_KEY:
        storage[key] = normalizeBackupChatMessages(rawValue, warnings);
        break;
      case CUSTOM_KNOWLEDGE_KEY:
        storage[key] = normalizeBackupCustomEntries(rawValue, warnings);
        break;
      case CUSTOM_KNOWLEDGE_BASE_KEY:
        storage[key] = normalizeBackupBaseSignature(rawValue, warnings);
        break;
      case LEARNED_KEY:
        storage[key] = normalizeBackupLearnedEntries(rawValue, warnings);
        break;
      case UNKNOWN_QUESTIONS_KEY:
        storage[key] = normalizeBackupUnknownQuestions(rawValue, warnings);
        break;
      case LEARNING_HISTORY_KEY:
        storage[key] = normalizeBackupLearningHistory(rawValue, warnings);
        break;
      case LEARNING_SETTINGS_KEY:
        storage[key] = normalizeBackupLearningSettings(rawValue, warnings);
        break;
      default:
        storage[key] = rawValue;
    }
  }

  const normalizedHistory = normalizeBackupKnowledgeHistory(knowledgeHistory, warnings);
  for (const warning of warnings) {
    options?.onWarning?.(warning);
  }

  return validateBackupPayload({
    format: BACKUP_FORMAT,
    schemaVersion: BACKUP_SCHEMA_VERSION,
    app: 'Demi',
    exportedAt: new Date().toISOString(),
    bundledKnowledge,
    storage,
    knowledgeHistory: normalizedHistory,
  });
}

export function parseFullBackup(jsonText: unknown) {
  if (typeof jsonText !== 'string' || !jsonText.trim()) {
    throw new Error('Tệp backup rỗng hoặc không có dữ liệu.');
  }
  let parsed;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    throw new Error('Tệp backup không phải JSON hợp lệ.');
  }
  return validateBackupPayload(parsed);
}

export function captureLocalBackupSnapshot(customStorage?: StorageLike | null) {
  const target = resolveStorage(customStorage);
  if (!target) return null;
  const previous = new Map();
  for (const key of ACTIVE_LOCAL_STORAGE_KEYS) {
    previous.set(key, target.getItem(key));
  }
  return previous;
}

export function restoreLocalBackupSnapshot(previous: unknown, customStorage?: StorageLike | null) {
  const target = resolveStorage(customStorage);
  if (!target || !(previous instanceof Map)) return false;
  return writeStorageAtomically(target, previous);
}

export function restoreFullBackup(payload: unknown, customStorage?: StorageLike | null) {
  let backup;
  try {
    backup = validateBackupPayload(payload);
  } catch {
    return false;
  }
  const target = resolveStorage(customStorage);
  if (!target) return false;

  const writes = new Map(ACTIVE_LOCAL_STORAGE_KEYS.map((key) => [
    key,
    backup.storage[key] === null ? null : JSON.stringify(backup.storage[key]),
  ]));
  for (const deprecatedKey of DEPRECATED_KNOWLEDGE_STORAGE_KEYS) {
    writes.set(deprecatedKey, null);
  }
  return writeStorageAtomically(target, writes);
}

const SEMANTIC_DUPLICATE_THRESHOLD = 0.78;

function questionText(item: unknown) {
  const record = item as UnknownRecord | null | undefined;
  return [
    (typeof record?.question === 'string' ? record.question : ''),
    ...(Array.isArray(record?.keywords) ? record.keywords : []),
  ].join(' ');
}
export function semanticDuplicate(left: unknown, right: unknown) {
  const wasmResult = wasmBackupReconcileEngine?.semanticDuplicate
    ? tryWasmWithFallback('semanticDuplicate', () =>
        wasmBackupReconcileEngine!.semanticDuplicate!(
          JSON.stringify(left ?? {}),
          JSON.stringify(right ?? {}),
          SEMANTIC_DUPLICATE_THRESHOLD,
        ),
      )
    : undefined;
  if (typeof wasmResult === 'boolean') return wasmResult;
  const a = prepareComparableText(questionText(left));
  const b = prepareComparableText(questionText(right));
  return Boolean(
    a.normalized &&
    b.normalized &&
    scorePreparedPair(a, b, SEMANTIC_DUPLICATE_THRESHOLD) >= SEMANTIC_DUPLICATE_THRESHOLD,
  );
}

function createSemanticPhraseIndex(initialEntries: readonly KnowledgeQaRecord[] = []) {
  const phrases: SemanticPhraseEntry[] = [];
  const entryIndexedNormalized = new Map<number, Set<string>>();
  const tokenPostings = new Map<string, number[]>();
  const ngramPostings = new Map<string, number[]>();
  let stampSeq = 0;
  let seenPhraseStamp = new Int32Array(256);

  const ensureSeenCapacity = (needed: number) => {
    if (needed <= seenPhraseStamp.length) return;
    let nextLen = seenPhraseStamp.length;
    while (nextLen < needed) nextLen *= 2;
    const grown = new Int32Array(nextLen);
    grown.set(seenPhraseStamp);
    seenPhraseStamp = grown;
  };

  const addPhrase = (entryIndex: number, rawPhrase: unknown) => {
    if (typeof rawPhrase !== 'string' || !rawPhrase.trim()) return;
    const prepared = prepareComparableText(rawPhrase);
    if (!prepared.normalized) return;
    let seenForEntry = entryIndexedNormalized.get(entryIndex);
    if (!seenForEntry) {
      seenForEntry = new Set();
      entryIndexedNormalized.set(entryIndex, seenForEntry);
    }
    if (seenForEntry.has(prepared.normalized)) return;
    seenForEntry.add(prepared.normalized);

    const phraseId = phrases.length;
    phrases.push({ entryIndex, prepared });
    ensureSeenCapacity(phrases.length);

    for (const token of prepared.tokens) {
      let bucket = tokenPostings.get(token);
      if (!bucket) {
        bucket = [];
        tokenPostings.set(token, bucket);
      }
      bucket.push(phraseId);
    }
    for (const gram of prepared.ngrams) {
      let bucket = ngramPostings.get(gram);
      if (!bucket) {
        bucket = [];
        ngramPostings.set(gram, bucket);
      }
      bucket.push(phraseId);
    }
  };

  const addEntry = (entry: UnknownRecord | null | undefined, entryIndex: number) => {
    if (!entry) return;
    addPhrase(entryIndex, entry.question);
    if (Array.isArray(entry.keywords)) {
      for (const kw of entry.keywords) addPhrase(entryIndex, kw);
    }
  };

  for (let index = 0; index < initialEntries.length; index += 1) {
    addEntry(initialEntries[index], index);
  }

  const findMatch = (questionValue: unknown, entries: readonly KnowledgeQaRecord[]) => {
    const qPrepared = prepareComparableText(questionValue);
    if (!qPrepared.normalized) return null;

    stampSeq += 1;
    if (stampSeq >= 0x7fffffff) {
      seenPhraseStamp.fill(0);
      stampSeq = 1;
    }
    const stamp = stampSeq;
    const candidatePhraseIds: number[] = [];

    for (const token of qPrepared.tokens) {
      const bucket = tokenPostings.get(token);
      if (!bucket) continue;
      for (let i = 0; i < bucket.length; i += 1) {
        const phraseId = bucket[i];
        if (seenPhraseStamp[phraseId] !== stamp) {
          seenPhraseStamp[phraseId] = stamp;
          candidatePhraseIds.push(phraseId);
        }
      }
    }

    const qNgramCount = qPrepared.ngrams.size;
    if (qNgramCount > 0) {
      const ngramBuckets: number[][] = [];
      for (const gram of qPrepared.ngrams) {
        const bucket = ngramPostings.get(gram);
        if (bucket) ngramBuckets.push(bucket);
      }
      const minSharedNgrams = Math.max(1, Math.ceil((qNgramCount + 1) / 4));
      const maxSkip = Math.min(minSharedNgrams - 1, qNgramCount - 1);
      const missingCount = qNgramCount - ngramBuckets.length;
      const presentBudget = Math.max(0, (qNgramCount - maxSkip) - missingCount);
      if (presentBudget > 0 && ngramBuckets.length > 0) {
        if (ngramBuckets.length > presentBudget) {
          ngramBuckets.sort((a, b) => a.length - b.length);
        }
        const limit = Math.min(presentBudget, ngramBuckets.length);
        for (let bIdx = 0; bIdx < limit; bIdx += 1) {
          const bucket = ngramBuckets[bIdx];
          for (let i = 0; i < bucket.length; i += 1) {
            const phraseId = bucket[i];
            if (seenPhraseStamp[phraseId] !== stamp) {
              seenPhraseStamp[phraseId] = stamp;
              candidatePhraseIds.push(phraseId);
            }
          }
        }
      }
    }

    if (!candidatePhraseIds.length) return null;
    if (candidatePhraseIds.length > 1) {
      candidatePhraseIds.sort((a, b) => phrases[a].entryIndex - phrases[b].entryIndex);
    }

    for (let i = 0; i < candidatePhraseIds.length; i += 1) {
      const { entryIndex, prepared } = phrases[candidatePhraseIds[i]];
      if (scorePreparedPair(qPrepared, prepared, SEMANTIC_DUPLICATE_THRESHOLD) >= SEMANTIC_DUPLICATE_THRESHOLD) {
        return { index: entryIndex, existing: entries[entryIndex] };
      }
    }
    return null;
  };

  return { addEntry, findMatch };
}

function validateExportCandidate(entry: unknown): entry is ExportCandidateRecord {
  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return false;
  const record = entry as UnknownRecord;
  return Boolean(
    typeof record.question === 'string' && record.question.trim() &&
    record.question.length <= KNOWLEDGE_LIMITS.maxQuestionLength &&
    typeof record.answer === 'string' && record.answer.trim() &&
    record.answer.length <= KNOWLEDGE_LIMITS.maxAnswerLength &&
    (record.keywords === undefined || (Array.isArray(record.keywords) &&
      record.keywords.every((word: unknown) => typeof word === 'string')))
  );
}

function mergeExportKeywords(existingKeywords: unknown, question: unknown, entryKeywords: unknown) {
  const cleanQuestion = typeof question === 'string' ? question.trim() : '';
  const learnedSources = Array.isArray(entryKeywords) && entryKeywords.length
    ? entryKeywords
    : extractKeywords(cleanQuestion);
  return normalizeRecordKeywords(
    [
      ...(cleanQuestion && cleanQuestion.length <= KNOWLEDGE_LIMITS.maxKeywordLength ? [cleanQuestion] : []),
      ...learnedSources,
      ...(cleanQuestion.length > KNOWLEDGE_LIMITS.maxKeywordLength ? extractKeywords(cleanQuestion) : []),
      ...(Array.isArray(existingKeywords) ? existingKeywords : []),
    ],
    { fallbackText: cleanQuestion },
  );
}

function buildResolutionRecord({
  action,
  recordId,
  learnedId = '',
  question,
  previousQuestion = '',
  previousAnswer,
  selectedAnswer = null,
  deleteOld = false,
  deletedRecordId = '',
}: ResolutionRecordParams) {
  return {
    action,
    recordId,
    ...(learnedId ? { learnedId } : {}),
    question,
    ...(previousQuestion ? { previousQuestion } : {}),
    previousAnswer,
    selectedAnswer,
    ...(deleteOld ? { deleteOld: true } : {}),
    ...(deletedRecordId ? { deletedRecordId } : {}),
  };
}

function normalizeConflictResolutionChoice(choice: unknown): ConflictResolutionChoice | null {
  if (typeof choice === 'string') {
    const action = choice === 'keep_learned' ? 'replace' : choice;
    return ['replace', 'keep_separate', 'keep_existing', 'skip'].includes(action)
      ? { action: action as ConflictResolutionChoice['action'], deleteOld: false }
      : null;
  }
  if (!choice || typeof choice !== 'object' || Array.isArray(choice)) return null;
  const record = choice as UnknownRecord;
  const rawAction = record.action === 'keep_learned' ? 'replace' : record.action;
  if (typeof rawAction !== 'string' ||
    !['replace', 'keep_separate', 'keep_existing', 'skip'].includes(rawAction)) return null;
  return {
    action: rawAction as ConflictResolutionChoice['action'],
    deleteOld: rawAction !== 'skip' && Boolean(record.deleteOld),
  };
}

interface ExportIdRegistry {
  has(id: string): boolean;
  add?(id: string): unknown;
}

function allocateExportRecordId(ids: ExportIdRegistry, preferredId: unknown, learnedIndex: number) {
  let recordId = typeof preferredId === 'string' ? preferredId.trim() : '';
  if (!recordId || ids.has(recordId)) {
    let suffix = 1;
    recordId = `learned-${learnedIndex}-${suffix}`;
    while (ids.has(recordId)) recordId = `learned-${learnedIndex}-${++suffix}`;
  }
  if (typeof ids.add === 'function') ids.add(recordId);
  return recordId;
}

interface VerifiedExportConflictParams {
  existingIndex: number;
  entry: UnknownRecord;
  candidate: { question: string; answer: string };
  learnedId: string;
  learnedIndex: number;
  resolution: string | null;
}

function applyVerifiedExportConflict(state: ExportReportState, {
  existingIndex,
  entry,
  candidate,
  learnedId,
  learnedIndex,
  resolution,
}: VerifiedExportConflictParams) {
  const { qaData, ids, semanticIndex, added, resolutions } = state;
  const existing = qaData[existingIndex];
  const existingQuestion = getRecordDisplayQuestion(existing);

  if (isSkipConflictResolution(resolution)) {
    qaData[existingIndex] = stampVerifiedRecord(existing, resolution);
    resolutions.push(buildResolutionRecord({
      action: resolution as string,
      recordId: existing.id,
      learnedId,
      question: candidate.question,
      previousAnswer: candidate.answer,
      selectedAnswer: resolution === 'skip' ? null : existing.answer,
    }));
    state.skipped += 1;
    return;
  }

  if (resolution === 'keep_separate') {
    const separateId = allocateExportRecordId(ids, learnedId, learnedIndex);
    const separateRecord = stampVerifiedRecord({
      id: separateId,
      keywords: mergeExportKeywords(null, candidate.question, entry.keywords),
      answer: candidate.answer,
    }, 'keep_separate');
    ids.set(separateId, qaData.length);
    added.push(separateRecord);
    qaData.push(separateRecord);
    semanticIndex.addEntry(separateRecord, qaData.length - 1);
    resolutions.push(buildResolutionRecord({
      action: 'keep_separate',
      recordId: separateId,
      learnedId,
      question: candidate.question,
      previousAnswer: existing.answer,
      selectedAnswer: candidate.answer,
    }));
    return;
  }

  const nextAction = resolution || 'replace';
  qaData[existingIndex] = stampVerifiedRecord({
    ...existing,
    keywords: mergeExportKeywords(existing.keywords, candidate.question, entry.keywords),
    answer: candidate.answer,
  }, nextAction);
  semanticIndex.addEntry(qaData[existingIndex], existingIndex);
  resolutions.push(buildResolutionRecord({
    action: 'replace',
    recordId: existing.id,
    learnedId,
    question: candidate.question,
    ...(existingQuestion && !areQuestionsEquivalent(existingQuestion, candidate.question)
      ? { previousQuestion: existingQuestion }
      : {}),
    previousAnswer: existing.answer,
    selectedAnswer: candidate.answer,
  }));
}

function initExportReportState(baseData: unknown, learnedEntries: readonly unknown[]): ExportReportState {
  const source = baseData as UnknownRecord | null | undefined;
  if (!source || typeof source !== 'object' || Array.isArray(source) ||
    !Array.isArray(source.qaData) || !Array.isArray(learnedEntries)) {
    throw new Error('Dữ liệu gốc hoặc danh sách kiến thức học không hợp lệ.');
  }
  const qaData = [...source.qaData] as KnowledgeQaRecord[];
  const ids = new Map<unknown, number>(
    qaData.map((item, index) => [item?.id, index] as [unknown, number]).filter(([id]) => id)
  );
  const semanticIndex = createSemanticPhraseIndex(qaData);
  return {
    qaData,
    ids,
    semanticIndex,
    added: [],
    duplicates: [],
    conflicts: [],
    resolutions: [],
    skipped: 0,
  };
}

function stepExportReportEntry(state: ExportReportState, entry: unknown, learnedIndex: number) {
  const { qaData, ids, semanticIndex, added, duplicates, conflicts, resolutions } = state;
  if (!validateExportCandidate(entry)) {
    conflicts.push({ learnedIndex, entry: entry as ExportCandidateRecord, reason: 'Câu hỏi, câu trả lời hoặc keywords không hợp lệ.' });
    return;
  }
  const cleanQuestion = getRecordDisplayQuestion(entry) || entry.question.trim();
  const candidate = { question: cleanQuestion, answer: entry.answer.trim() };
  const normalizedEntry = cleanQuestion === entry.question ? entry : { ...entry, question: cleanQuestion };
  const { verified: isVerified, conflictResolution: entryResolution } = normalizeRecordVerification(entry);
  const id = typeof entry.id === 'string' ? entry.id.trim() : '';
  const sameIdIndex = id ? ids.get(id) : undefined;
  if (sameIdIndex !== undefined) {
    const existing = qaData[sameIdIndex];
    const existingQuestion = getRecordDisplayQuestion(existing);
    const isEquivalent = areQuestionsEquivalent(existingQuestion, candidate.question) ||
      semanticDuplicate({ question: candidate.question, keywords: entry.keywords }, existing);
    if (isEquivalent) {
      if (existing.answer === candidate.answer) {
        if (isVerified) {
          qaData[sameIdIndex] = stampVerifiedRecord(existing, entryResolution);
        }
        duplicates.push({ learnedIndex, entry: normalizedEntry, existingIndex: sameIdIndex, existing, sameAnswer: true });
      } else if (isVerified && isSkipConflictResolution(entryResolution)) {
        applyVerifiedExportConflict(state, {
          existingIndex: sameIdIndex,
          entry,
          candidate,
          learnedId: id,
          learnedIndex,
          resolution: entryResolution,
        });
      } else {
        qaData[sameIdIndex] = stampVerifiedRecord({
          ...existing,
          keywords: mergeExportKeywords(existing.keywords, candidate.question, entry.keywords),
          answer: candidate.answer,
        }, entryResolution || 'replace');
        semanticIndex.addEntry(qaData[sameIdIndex], sameIdIndex);
        resolutions.push(buildResolutionRecord({
          action: 'replace',
          recordId: existing.id,
          learnedId: id,
          question: candidate.question,
          previousAnswer: existing.answer,
          selectedAnswer: candidate.answer,
        }));
      }
      return;
    }
    if (isVerified) {
      applyVerifiedExportConflict(state, {
        existingIndex: sameIdIndex,
        entry,
        candidate,
        learnedId: id,
        learnedIndex,
        resolution: entryResolution,
      });
      return;
    }
    conflicts.push({
      learnedIndex,
      entry: normalizedEntry,
      existingIndex: sameIdIndex,
      existing: { ...existing, question: existingQuestion },
      reason: 'Trùng ID với bản ghi hiện có nhưng nội dung câu hỏi khác; cần chọn cách xử lý.',
      sameAnswer: existing.answer === candidate.answer,
    });
    return;
  }
  const match = semanticIndex.findMatch(candidate.question, qaData);
  if (match) {
    if (match.existing.answer === candidate.answer) {
      if (isVerified) {
        qaData[match.index] = stampVerifiedRecord(match.existing, entryResolution);
      }
      duplicates.push({
        learnedIndex,
        entry: normalizedEntry,
        existingIndex: match.index,
        existing: { ...match.existing, question: getRecordDisplayQuestion(match.existing) },
        reason: 'Bản ghi trùng ngữ nghĩa và cùng câu trả lời.',
        sameAnswer: true,
      });
      return;
    }
    if (isVerified) {
      applyVerifiedExportConflict(state, {
        existingIndex: match.index,
        entry,
        candidate,
        learnedId: id,
        learnedIndex,
        resolution: entryResolution,
      });
      return;
    }
    conflicts.push({
      learnedIndex,
      entry: normalizedEntry,
      existingIndex: match.index,
      existing: { ...match.existing, question: getRecordDisplayQuestion(match.existing) },
      reason: 'Câu hỏi gần nghĩa nhưng câu trả lời khác; cần chọn bản ghi giữ lại.',
      sameAnswer: false,
    });
    return;
  }
  if (!id || ids.has(id)) {
    conflicts.push({ learnedIndex, entry, reason: 'ID bị trống hoặc trùng với bản ghi khác.' });
    return;
  }
  ids.set(id, qaData.length);
  const record = {
    id,
    keywords: mergeExportKeywords(null, candidate.question, entry.keywords),
    answer: candidate.answer,
    ...pickRecordVerification(entry),
  };
  added.push(record);
  qaData.push(record);
  semanticIndex.addEntry(record, qaData.length - 1);
}

function finalizeExportReportState(baseData: unknown, learnedEntries: readonly unknown[], state: ExportReportState): KnowledgeExportReport {
  const { qaData, added, duplicates, conflicts, resolutions, skipped } = state;
  return {
    data: { ...(baseData as UnknownRecord), qaData },
    conflicts,
    duplicates,
    resolutions,
    stats: {
      original: ((baseData as UnknownRecord).qaData as unknown[]).length,
      learned: learnedEntries.length,
      added: added.length,
      duplicates: duplicates.length,
      conflicts: conflicts.length,
      skipped,
      total: qaData.length,
    },
  };
}

export function createKnowledgeExportReport(baseData: unknown, learnedEntries: readonly unknown[]): KnowledgeExportReport {
  const wasmReport = wasmBackupReconcileEngine?.createKnowledgeExportReport
    ? tryWasmWithFallback('createKnowledgeExportReport', () =>
        JSON.parse(
          wasmBackupReconcileEngine!.createKnowledgeExportReport!(
            JSON.stringify(baseData),
            JSON.stringify(learnedEntries),
            SEMANTIC_DUPLICATE_THRESHOLD,
          ),
        ) as KnowledgeExportReport,
      )
    : undefined;
  if (wasmReport && wasmReport.data && wasmReport.stats) {
    return wasmReport;
  }
  const state = initExportReportState(baseData, learnedEntries);
  for (let learnedIndex = 0; learnedIndex < learnedEntries.length; learnedIndex += 1) {
    stepExportReportEntry(state, learnedEntries[learnedIndex], learnedIndex);
  }
  return finalizeExportReportState(baseData, learnedEntries, state);
}

/**
 * @typedef {{
 *   suggestedQuestions?: Array<unknown>,
 *   legalSources?: Array<unknown>,
 *   qaData: Array<Record<string, unknown>>,
 *   [key: string]: unknown,
 * }} KnowledgeBasePayload
 *
 * @typedef {{
 *   data: KnowledgeBasePayload,
 *   conflicts: Array<Record<string, unknown>>,
 *   duplicates: Array<Record<string, unknown>>,
 *   resolutions: Array<Record<string, unknown>>,
 *   stats: Record<string, number>,
 * }} KnowledgeExportReport
 *
 * @param {KnowledgeBasePayload} baseData
 * @param {Array<Record<string, unknown>>} learnedEntries
 * @param {{
 *   onProgress?: (progress: { stage: string, processed: number, total: number }) => void,
 *   signal?: AbortSignal,
 *   chunkSize?: number,
 *   yieldBetweenChunks?: boolean,
 * }} [options]
 */
export async function createKnowledgeExportReportAsync(
  baseData: unknown,
  learnedEntries: readonly unknown[],
  { onProgress, signal, chunkSize = 40, yieldBetweenChunks = true }: ExportReportOptions = {},
): Promise<KnowledgeExportReport> {
  if (signal?.aborted) {
    throw createAbortError('Đã hủy quá trình xuất dữ liệu.');
  }
  const state = initExportReportState(baseData, learnedEntries);
  const total = learnedEntries.length;
  onProgress?.({ stage: 'scan', processed: 0, total });

  for (let learnedIndex = 0; learnedIndex < total; learnedIndex += 1) {
    if (signal?.aborted) {
      throw createAbortError('Đã hủy quá trình xuất dữ liệu.');
    }
    stepExportReportEntry(state, learnedEntries[learnedIndex], learnedIndex);
    const processed = learnedIndex + 1;
    if (processed % chunkSize === 0 || processed === total) {
      onProgress?.({ stage: 'scan', processed, total });
      if (yieldBetweenChunks && processed < total) {
        await yieldToMainThread();
      }
    }
  }
  return finalizeExportReportState(baseData, learnedEntries, state);
}

/**
 * @param {KnowledgeBasePayload} baseData
 * @param {Array<Record<string, unknown>>} learnedEntries
 * @param {Array<string | { action: string, deleteOld?: boolean }>} resolutions
 * @param {KnowledgeExportReport | null} [precomputedReport]
 */
function stripDeletedRecordId(item: ExportResolutionRecord) {
  const clone = { ...item };
  delete clone.deletedRecordId;
  return clone;
}

/**
 * @param {Record<string, unknown>} baseData
 * @param {Array<Record<string, unknown>>} learnedEntries
 * @param {Array<string | Record<string, unknown>>} resolutions
 * @param {KnowledgeExportReport | null} [precomputedReport]
 */
export function resolveKnowledgeExportConflicts(
  baseData: unknown,
  learnedEntries: readonly unknown[],
  resolutions: unknown,
  precomputedReport: KnowledgeExportReport | null = null,
): KnowledgeExportReport {
  const report = precomputedReport &&
    precomputedReport.data &&
    Array.isArray(precomputedReport.conflicts) &&
    Array.isArray(precomputedReport.resolutions) &&
    precomputedReport.stats?.learned === learnedEntries.length
    ? precomputedReport
    : createKnowledgeExportReport(baseData, learnedEntries);
  if (!report.conflicts.length) return report;

  if (!Array.isArray(resolutions) || resolutions.length !== report.conflicts.length) {
    return report;
  }
  const normalizedChoices = resolutions.map(normalizeConflictResolutionChoice);
  if (normalizedChoices.some((choice) => !choice)) {
    return report;
  }
  const choices = normalizedChoices as ConflictResolutionChoice[];
  if (report.conflicts.some((conflict, index) =>
    ['replace', 'keep_separate'].includes(choices[index].action) &&
    !validateExportCandidate(conflict.entry))) {
    return report;
  }

  const qaData = [...report.data.qaData];
  const ids = new Set(qaData.map((item) => item?.id).filter(Boolean));
  const deletedIndices = new Set();
  const resolvedRecords = [...report.resolutions];
  const replacedRecordIds = new Set(
    resolvedRecords
      .filter((item) => item?.action === 'replace' && item.recordId)
      .map((item) => item.recordId),
  );
  let added = report.stats.added;
  let skipped = report.stats.skipped || 0;

  const allocateUniqueId = (preferredId: unknown, learnedIndex: number) => allocateExportRecordId(ids, preferredId, learnedIndex);

  report.conflicts.forEach((conflict, index) => {
    const choice = choices[index];
    const { entry, learnedIndex } = conflict;
    const existingIndex = conflict.existingIndex ?? -1;
    if (!validateExportCandidate(entry)) {
      skipped += 1;
      return;
    }
    const cleanQuestion = getRecordDisplayQuestion(entry) || entry.question.trim();
    const candidate = { question: cleanQuestion, answer: entry.answer.trim() };
    const requestedId = typeof entry.id === 'string' ? entry.id.trim() : '';
    const hasExistingTarget = Number.isInteger(existingIndex) &&
      existingIndex >= 0 &&
      existingIndex < qaData.length;

    if (isSkipConflictResolution(choice.action)) {
      if (hasExistingTarget) {
        const target = qaData[existingIndex];
        const stampedAction = replacedRecordIds.has(target.id) ? 'replace' : choice.action;
        qaData[existingIndex] = stampVerifiedRecord(target, stampedAction);
        resolvedRecords.push(buildResolutionRecord({
          action: choice.action,
          recordId: target.id,
          learnedId: requestedId,
          question: candidate.question,
          previousAnswer: candidate.answer,
          ...(choice.action === 'keep_existing'
            ? { selectedAnswer: target.answer, deleteOld: choice.deleteOld }
            : {}),
        }));
      }
      skipped += 1;
      return;
    }

    if (choice.action === 'keep_separate') {
      const separateId = allocateUniqueId(requestedId, learnedIndex);
      qaData.push(stampVerifiedRecord({
        id: separateId,
        keywords: mergeExportKeywords(null, candidate.question, entry.keywords),
        answer: candidate.answer,
      }, 'keep_separate'));
      added += 1;
      let deletedRecordId = '';
      if (choice.deleteOld && hasExistingTarget) {
        deletedIndices.add(existingIndex);
        deletedRecordId = qaData[existingIndex].id;
      }
      resolvedRecords.push(buildResolutionRecord({
        action: 'keep_separate',
        recordId: separateId,
        learnedId: requestedId,
        question: candidate.question,
        previousAnswer: hasExistingTarget ? qaData[existingIndex].answer : '',
        selectedAnswer: candidate.answer,
        deleteOld: choice.deleteOld,
        deletedRecordId,
      }));
      return;
    }

    if (hasExistingTarget) {
      deletedIndices.delete(existingIndex);
      const target = qaData[existingIndex];
      const previousAnswer = target.answer;
      const previousQuestion = getRecordDisplayQuestion(target);
      qaData[existingIndex] = stampVerifiedRecord({
        ...target,
        keywords: mergeExportKeywords(target.keywords, candidate.question, entry.keywords),
        answer: candidate.answer,
      }, 'replace');
      replacedRecordIds.add(target.id);
      let deletedRecordId = '';
      if (choice.deleteOld && requestedId && requestedId !== target.id) {
        for (let qIdx = 0; qIdx < qaData.length; qIdx += 1) {
          if (qIdx !== existingIndex && qaData[qIdx]?.id === requestedId) {
            deletedIndices.add(qIdx);
            deletedRecordId = requestedId;
          }
        }
      }
      resolvedRecords.push(buildResolutionRecord({
        action: 'replace',
        recordId: target.id,
        learnedId: requestedId,
        question: candidate.question,
        ...(previousQuestion && !areQuestionsEquivalent(previousQuestion, candidate.question)
          ? { previousQuestion }
          : {}),
        previousAnswer,
        selectedAnswer: candidate.answer,
        deleteOld: choice.deleteOld,
        deletedRecordId,
      }));
      return;
    }

    const addedId = allocateUniqueId(requestedId, learnedIndex);
    qaData.push(stampVerifiedRecord({
      id: addedId,
      keywords: mergeExportKeywords(null, candidate.question, entry.keywords),
      answer: candidate.answer,
    }, 'replace'));
    added += 1;
    resolvedRecords.push(buildResolutionRecord({
      action: 'replace',
      recordId: addedId,
      learnedId: requestedId,
      question: candidate.question,
      previousAnswer: '',
      selectedAnswer: candidate.answer,
      deleteOld: choice.deleteOld,
    }));
  });

  const finalQaData = deletedIndices.size
    ? qaData.filter((_, index) => !deletedIndices.has(index))
    : qaData;
  const remainingIds = new Set(finalQaData.map((item) => item?.id).filter(Boolean));
  const sanitizedResolutions = resolvedRecords.map((item) => (
    item.deletedRecordId && remainingIds.has(item.deletedRecordId)
      ? stripDeletedRecordId(item)
      : item
  ));

  const data = { ...(baseData as UnknownRecord), qaData: finalQaData };
  return {
    data,
    conflicts: [],
    duplicates: report.duplicates,
    resolutions: sanitizedResolutions,
    stats: {
      ...report.stats,
      added,
      conflicts: 0,
      total: finalQaData.length,
      skipped,
    },
  };
}

function triggerJsonBlobDownload(blob: Blob, fileName: string) {
  const fileUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = fileUrl;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL?.(fileUrl), 60000);
}


function hasLargeArraySubtree(
  value: unknown,
  threshold: number,
  cache: WeakMap<object, boolean> = new WeakMap(),
  visiting: WeakSet<object> = new WeakSet(),
): boolean {
  if (!value || typeof value !== 'object') return false;
  if (cache.has(value)) return cache.get(value) === true;
  if (visiting.has(value)) return false;
  visiting.add(value);
  let result = false;
  if (Array.isArray(value)) {
    result = value.length > threshold || value.some((item) => hasLargeArraySubtree(item, threshold, cache, visiting));
  } else {
    const keys = Object.keys(value);
    for (let index = 0; index < keys.length; index += 1) {
      if (hasLargeArraySubtree((value as UnknownRecord)[keys[index]], threshold, cache, visiting)) {
        result = true;
        break;
      }
    }
  }
  visiting.delete(value);
  cache.set(value, result);
  return result;
}

function indentMultilineJson(jsonString: string, indentUnit: string) {
  return indentUnit ? jsonString.replace(/\n/g, `\n${indentUnit}`) : jsonString;
}

async function appendPrettyJsonParts(
  parts: string[],
  value: unknown,
  indentLevel: number,
  chunkSize: number,
  subtreeCache: WeakMap<object, boolean> = new WeakMap(),
) {
  const indent = '  '.repeat(indentLevel);
  if (!hasLargeArraySubtree(value, chunkSize, subtreeCache)) {
    parts.push(indentMultilineJson(JSON.stringify(value, null, 2), indent));
    return;
  }

  if (Array.isArray(value)) {
    if (value.length === 0) {
      parts.push('[]');
      return;
    }
    const childIndent = '  '.repeat(indentLevel + 1);
    parts.push('[\n');
    for (let index = 0; index < value.length; index += 1) {
      const element = value[index];
      if (index > 0) parts.push(',\n');
      parts.push(childIndent);
      if (element === undefined || typeof element === 'function' || typeof element === 'symbol') {
        parts.push('null');
      } else if (hasLargeArraySubtree(element, chunkSize, subtreeCache)) {
        await appendPrettyJsonParts(parts, element, indentLevel + 1, chunkSize, subtreeCache);
      } else {
        parts.push(indentMultilineJson(JSON.stringify(element, null, 2), childIndent));
      }
      if ((index + 1) % chunkSize === 0) {
        await yieldToMainThread();
      }
    }
    parts.push(`\n${indent}]`);
    return;
  }

  const record = value as UnknownRecord;
  const serializableKeys = Object.keys(record).filter((key) => {
    const prop = record[key];
    return prop !== undefined && typeof prop !== 'function' && typeof prop !== 'symbol';
  });
  if (serializableKeys.length === 0) {
    parts.push('{}');
    return;
  }
  const childIndent = '  '.repeat(indentLevel + 1);
  parts.push('{\n');
  for (let index = 0; index < serializableKeys.length; index += 1) {
    const key = serializableKeys[index];
    if (index > 0) parts.push(',\n');
    parts.push(`${childIndent}${JSON.stringify(key)}: `);
    await appendPrettyJsonParts(parts, record[key], indentLevel + 1, chunkSize, subtreeCache);
  }
  parts.push(`\n${indent}}`);
}

export async function serializeJsonBlobAsync(data: unknown, { chunkSize = 500 }: { chunkSize?: number } = {}) {
  const parts: string[] = [];
  await appendPrettyJsonParts(parts, data, 0, chunkSize, new WeakMap());
  return new Blob(parts, { type: 'application/json' });
}

export async function downloadJsonFileAsync(data: unknown, fileName: string, { chunkSize = 500 }: { chunkSize?: number } = {}) {
  const file = await serializeJsonBlobAsync(data, { chunkSize });
  triggerJsonBlobDownload(file, fileName);
}


