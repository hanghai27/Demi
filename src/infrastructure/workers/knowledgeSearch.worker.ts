import {
  assertValidKnowledgeSource,
  buildRecordEmbeddingInput,
  computeQueryCoverage,
  DEMF_QUERY_FILLER_TOKENS,
  extractDocumentIdentifiers,
  foldVietnameseText,
  formatErrorMessage,
  type KnowledgeExportReport,
  mergeHybridRankedCandidates,
  shouldUseOfflineEmbeddingOnly,
  sliceTextHeadSafe,
  tokenizeDemfText,
  type UnknownRecord,
} from '../../utils/coreUtils.ts';
export {
  computeQueryCoverage,
  extractDocumentIdentifiers,
  foldVietnameseText,
  tokenizeDemfText,
};
import {
  getDemiWasmMemory,
  installWasmEngines,
  loadDemiWasm,
  type DemiWasmFlatIndexConstructor,
  type DemiWasmFlatIndexHandle,
} from '../../bindings/demiWasm.ts';
import { findBestAnswer } from '../../engines/engines.ts';
import {
  OFFLINE_EMBEDDING_DIMENSIONS,
  embedTextOffline,
  embedTextOfflineInto,
  installPretrainedEmbeddingModel,
  removePretrainedEmbeddingModel,
  tryNormalizeQueryVectorL2,
} from '../../engines/engines.ts';
import {
  installKnowledgePack,
  prepareVerifiedExportReport,
  resolveVerifiedExportReport,
  type ExportProgressInfo,
} from '../../features/chat/chatRuntime.ts';
import * as knowledgeStoreModule from '../knowledgeStore.ts';
import {
  clearPretrainedEmbeddingIndex,
  closeSqliteKnowledgeDb,
  deserializeRpcArgs,
  rebuildPretrainedEmbeddingIndex,
  requireSqliteKnowledgeDb,
  setKnowledgeMetadata,
  sqliteEnsureActiveGeneration,
  sqliteGetPretrainedEmbeddingMetadata,
  sqliteSearchCandidates,
  sqliteSearchPretrainedKnowledgeVectors,
  sqliteSearchPretrainedVectors,
  type GenerationKnowledgeRecord,
  type KnowledgeProgress,
  type KnowledgeSearchResult,
  type SqliteDatabase,
} from '../knowledgeStore.ts';

// ---------------------------------------------------------------------------
// DEMF v2 (Demi Embedded Memory Format) in-RAM flat knowledge index buffer.
//
// Stores all active records in three contiguous TypedArrays:
//   1. metaTable (Uint32Array): fixed-stride metadata & byte-slice descriptors
//   2. utf8Blob (Uint8Array): power-of-2 growing UTF-8 string arena
//   3. vectorMatrix (Float32Array): contiguous L2-normalized embedding matrix
//
// Sequential cursor loading from SQLite and cosine Top-K scans avoid holding
// per-record JS objects in RAM; UTF-8 strings are decoded lazily only for the
// final Top-K winners.
// ---------------------------------------------------------------------------

export const DEMF_MAGIC = 0x464d4544; // 'DEMF'
export const DEMF_VERSION = 2;

const META_ID_OFFSET = 0;
const META_ID_LEN = 1;
const META_QUESTION_OFFSET = 2;
const META_QUESTION_LEN = 3;
const META_ANSWER_OFFSET = 4;
const META_ANSWER_LEN = 5;
const META_KEYWORDS_OFFSET = 6;
const META_KEYWORDS_LEN = 7;
const META_CATEGORY_OFFSET = 8;
const META_CATEGORY_LEN = 9;
const META_FLAGS = 10;
const META_TOKEN_COUNT = 11;
export const DEMF_META_STRIDE_U32 = 12;

const SOURCE_CODE_MASK = 0b11;
const FLAG_ACTIVE = 1 << 2;
const FLAG_APPROVED = 1 << 3;

const DEFAULT_INITIAL_SLOTS = 64;
const DEFAULT_INITIAL_BLOB_BYTES = 4096;
const COMPACT_DEAD_BYTE_MIN = 65_536;
const COMPACT_DEAD_SLOT_MIN = 1024;
const MAX_UTF8_BLOB_BYTES = 0xffff_ffff;
const KEYWORD_SEPARATOR = '\u001f';
const DEMF_BM25_K1 = 1.2;
const DEMF_BM25_B = 0.75;
const DEMF_LEXICAL_SATURATION_K = 1.5;
const DEMF_STAGE1_MIN_POOL = 30;
const DEMF_STAGE1_KEYWORD_RESCUE_LIMIT = 40;
const DEMF_VECTOR_WEIGHT = 0.7;
const DEMF_LEXICAL_WEIGHT = 0.3;
const DEMF_RARE_VECTOR_WEIGHT = 0.45;
const DEMF_RARE_LEXICAL_WEIGHT = 0.55;
const DEMF_RARE_CORPUS_MIN_DOCS = 25;

function buildSlotLexicalText(question: string, answer: string, packedKeywords: string): string {
  const kwText = packedKeywords ? packedKeywords.split(KEYWORD_SEPARATOR).join(' ') : '';
  return [question, answer, kwText].filter(Boolean).join(' ');
}

function extractFoldedKeywordTokens(text: string): string[] {
  const tokens = tokenizeDemfText(text);
  const unique = new Set<string>();
  for (let i = 0; i < tokens.length; i += 1) {
    const token = tokens[i];
    const folded = foldVietnameseText(token);
    if (!folded) continue;
    if (DEMF_QUERY_FILLER_TOKENS.has(token) || DEMF_QUERY_FILLER_TOKENS.has(folded)) {
      continue;
    }
    if (!/\d/.test(folded) && folded.length < 2) continue;
    unique.add(folded);
  }
  return [...unique];
}

function collectKeywordRescueSlots(
  queryText: string,
  foldedTokenIndex: ReadonlyMap<string, ReadonlySet<number>>,
  foldedDfMap: ReadonlyMap<string, number>,
  totalDocs: number,
  maxSlots: number,
  predicate: (slot: number) => boolean,
): number[] {
  const keywords = extractFoldedKeywordTokens(queryText);
  if (keywords.length === 0 || foldedTokenIndex.size === 0 || totalDocs <= 0) {
    return [];
  }
  const hitScores = new Map<number, number>();
  const N = Math.max(1, totalDocs);
  for (let i = 0; i < keywords.length; i += 1) {
    const kw = keywords[i];
    const bucket = foldedTokenIndex.get(kw);
    if (!bucket || bucket.size === 0) continue;
    const df = foldedDfMap.get(kw) ?? bucket.size;
    // Skip overly common terms that appear in almost every document unless very small corpus.
    if (N >= 25 && df > N * 0.6) continue;
    const idfWeight = Math.log(1 + (N - df + 0.5) / (df + 0.5));
    for (const slot of bucket) {
      if (!predicate(slot)) continue;
      hitScores.set(slot, (hitScores.get(slot) ?? 0) + idfWeight);
    }
  }
  if (hitScores.size === 0) return [];
  return [...hitScores.entries()]
    .sort((left, right) => right[1] - left[1] || left[0] - right[0])
    .slice(0, maxSlots)
    .map(([slot]) => slot);
}

const SOURCE_TO_CODE: Record<string, number> = {
  bundled: 0,
  custom: 1,
  learned: 2,
  pack: 3,
};

const CODE_TO_SOURCE = ['bundled', 'custom', 'learned', 'pack'] as const;

interface CursorSqliteStatement {
  bind(values: (string | number | null | Uint8Array | Int8Array)[]): unknown;
  step(): boolean;
  get(target: Record<string, unknown>): Record<string, unknown>;
  getString?: (ndx: number) => string | null;
  reset(): void;
  finalize(): void;
}

export interface FlatKnowledgeRecordInput {
  id: string;
  source?: string;
  question?: unknown;
  answer?: unknown;
  keywords?: unknown;
  aliases?: unknown;
  categoryId?: unknown;
  category?: unknown;
  status?: unknown;
}

export interface FlatIndexDecodedRecord {
  id: string;
  source: string;
  question: string;
  answer: string;
  keywords: string[];
  categoryId: string;
  status: string;
}

export interface FlatIndexSearchMatch {
  slot: number;
  score: number;
  vectorScore?: number;
  lexicalScore?: number;
  bm25Raw?: number;
  matchedIdentifiers?: string[];
  questionCoverage?: number;
  record: FlatIndexDecodedRecord;
}

export interface FlatIndexSearchOptions {
  source?: string | null;
  limit?: number;
  minScore?: number;
  approvedOnly?: boolean;
}

export interface FlatKnowledgeIndexOptions {
  dimensions?: number;
  initialSlotCapacity?: number;
  initialBlobCapacity?: number;
}

export interface FlatKnowledgeIndexStats {
  format: 'DEMF';
  version: number;
  generationId: string | null;
  dimensions: number;
  activeRecords: number;
  slotCount: number;
  slotCapacity: number;
  metaTableBytes: number;
  utf8BlobBytes: number;
  utf8UsedBytes: number;
  deadUtf8Bytes: number;
  vectorMatrixBytes: number;
  totalBufferBytes: number;
  totalTokens: number;
  avgDocLen: number;
  vocabularySize: number;
  identifierCount: number;
  wasmLinearMemoryBytes?: number;
}

function nextPowerOfTwo(value: number): number {
  if (!Number.isFinite(value) || value <= 1) return 1;
  let power = 1;
  const target = Math.ceil(value);
  while (power < target) {
    power *= 2;
  }
  return power;
}

function makeRecordLookupKey(source: string, id: string): string {
  return `${source}\u0000${id}`;
}

function mergeKeywordStrings(rawKeywords: unknown, rawAliases: unknown): string {
  const seen = new Set<string>();
  const merged: string[] = [];
  const pushList = (list: unknown) => {
    if (!Array.isArray(list)) return;
    for (let i = 0; i < list.length; i += 1) {
      const item = list[i];
      if (typeof item !== 'string') continue;
      const trimmed = item.trim();
      if (!trimmed || seen.has(trimmed)) continue;
      seen.add(trimmed);
      merged.push(trimmed);
    }
  };
  pushList(rawKeywords);
  pushList(rawAliases);
  return merged.length > 0 ? merged.join(KEYWORD_SEPARATOR) : '';
}

function extractRecordCategoryId(categoryId: unknown, category: unknown): string {
  if (typeof categoryId === 'string' && categoryId.trim()) return categoryId.trim();
  if (typeof category === 'string' && category.trim()) return category.trim();
  return 'general';
}

function isRecordApprovedStatus(status: unknown): boolean {
  return !status || status === 'approved' || status === 'published';
}

function siftUpMinHeap(
  slots: Int32Array,
  scores: Float64Array,
  startIndex: number,
): void {
  let index = startIndex;
  while (index > 0) {
    const parent = (index - 1) >> 1;
    if (scores[parent] <= scores[index]) break;
    const tmpSlot = slots[parent];
    const tmpScore = scores[parent];
    slots[parent] = slots[index];
    scores[parent] = scores[index];
    slots[index] = tmpSlot;
    scores[index] = tmpScore;
    index = parent;
  }
}

function siftDownMinHeap(
  slots: Int32Array,
  scores: Float64Array,
  heapSize: number,
): void {
  let index = 0;
  while (true) {
    const left = index * 2 + 1;
    if (left >= heapSize) break;
    const right = left + 1;
    const smallest = right < heapSize && scores[right] < scores[left] ? right : left;
    if (scores[index] <= scores[smallest]) break;
    const tmpSlot = slots[index];
    const tmpScore = scores[index];
    slots[index] = slots[smallest];
    scores[index] = scores[smallest];
    slots[smallest] = tmpSlot;
    scores[smallest] = tmpScore;
    index = smallest;
  }
}

export class FlatKnowledgeIndexBuffer {
  readonly magic = DEMF_MAGIC;
  readonly version = DEMF_VERSION;
  readonly dimensions: number;

  private readonly initialSlotCapacity: number;
  private readonly initialBlobCapacity: number;
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder();

  private _metaTable: Uint32Array;
  private _utf8Blob: Uint8Array;
  private _vectorMatrix: Float32Array;
  private _generationId: string | null = null;
  private _slotCapacity: number;
  private _slotCount = 0;
  private _activeCount = 0;
  private _blobUsedBytes = 0;
  private _deadUtf8Bytes = 0;
  private _totalTokens = 0;
  private readonly slotLookup = new Map<string, number>();
  private readonly freeSlots: number[] = [];
  private readonly _dfMap = new Map<string, number>();
  private readonly _foldedDfMap = new Map<string, number>();
  private readonly _foldedTokenIndex = new Map<string, Set<number>>();
  private readonly _identifierIndex = new Map<string, Set<number>>();
  private rustBackend: DemiWasmFlatIndexHandle | null = null;
  private rustMemory: WebAssembly.Memory | null = null;

  constructor({
    dimensions = OFFLINE_EMBEDDING_DIMENSIONS,
    initialSlotCapacity = DEFAULT_INITIAL_SLOTS,
    initialBlobCapacity = DEFAULT_INITIAL_BLOB_BYTES,
  }: FlatKnowledgeIndexOptions = {}) {
    if (!Number.isInteger(dimensions) || dimensions < 32 || dimensions > 4096) {
      throw new RangeError('Số chiều vector DEMF v2 phải nằm trong khoảng 32–4.096.');
    }
    this.dimensions = dimensions;
    this.initialSlotCapacity = nextPowerOfTwo(Math.max(16, initialSlotCapacity));
    this.initialBlobCapacity = nextPowerOfTwo(Math.max(256, initialBlobCapacity));
    this._slotCapacity = this.initialSlotCapacity;
    this._metaTable = new Uint32Array(this._slotCapacity * DEMF_META_STRIDE_U32);
    this._utf8Blob = new Uint8Array(this.initialBlobCapacity);
    this._vectorMatrix = new Float32Array(this._slotCapacity * this.dimensions);
  }

  get isRustActive(): boolean {
    return this.rustBackend !== null;
  }

  enableRustBackend(
    FlatIndexCtor: DemiWasmFlatIndexConstructor,
    memory: WebAssembly.Memory | null,
  ): void {
    if (this.rustBackend) {
      this.rustBackend.free();
      this.rustBackend = null;
    }
    this.rustBackend = new FlatIndexCtor(
      this.dimensions,
      this.initialSlotCapacity,
      this.initialBlobCapacity,
    );
    this.rustMemory = memory;
    if (this._generationId) {
      this.rustBackend.clear(this._generationId);
    }
  }

  disableRustBackend(): void {
    if (this.rustBackend) {
      this.rustBackend.free();
      this.rustBackend = null;
    }
    this.rustMemory = null;
  }

  get metaTable(): Uint32Array {
    if (this.rustBackend && this.rustMemory) {
      return new Uint32Array(
        this.rustMemory.buffer,
        this.rustBackend.meta_table_ptr(),
        this.rustBackend.meta_table_len(),
      );
    }
    return this._metaTable;
  }

  get utf8Blob(): Uint8Array {
    if (this.rustBackend && this.rustMemory) {
      return new Uint8Array(
        this.rustMemory.buffer,
        this.rustBackend.utf8_blob_ptr(),
        this.rustBackend.utf8_blob_len(),
      );
    }
    return this._utf8Blob;
  }

  get vectorMatrix(): Float32Array {
    if (this.rustBackend && this.rustMemory) {
      return new Float32Array(
        this.rustMemory.buffer,
        this.rustBackend.vector_matrix_ptr(),
        this.rustBackend.vector_matrix_len(),
      );
    }
    return this._vectorMatrix;
  }

  get generationId(): string | null {
    if (this.rustBackend) {
      return this.rustBackend.generation_id ?? null;
    }
    return this._generationId;
  }

  get count(): number {
    return this.rustBackend ? this.rustBackend.count : this._activeCount;
  }

  get slotCount(): number {
    return this.rustBackend ? this.rustBackend.slot_count : this._slotCount;
  }

  get slotCapacity(): number {
    return this.rustBackend ? this.rustBackend.slot_capacity : this._slotCapacity;
  }

  get utf8UsedBytes(): number {
    return this.rustBackend ? this.rustBackend.utf8_used_bytes : this._blobUsedBytes;
  }

  get totalTokens(): number {
    return this.rustBackend ? this.rustBackend.total_tokens : this._totalTokens;
  }

  get avgDocLen(): number {
    if (this.rustBackend) {
      return this.rustBackend.avg_doc_len;
    }
    return this._activeCount > 0 ? this._totalTokens / this._activeCount : 0;
  }

  get dfMap(): ReadonlyMap<string, number> {
    return this._dfMap;
  }

  get foldedDfMap(): ReadonlyMap<string, number> {
    return this._foldedDfMap;
  }

  get foldedTokenIndex(): ReadonlyMap<string, ReadonlySet<number>> {
    return this._foldedTokenIndex;
  }

  get identifierIndex(): ReadonlyMap<string, ReadonlySet<number>> {
    return this._identifierIndex;
  }

  getTokenCountForSlot(slot: number): number {
    if (this.rustBackend) {
      return this.rustBackend.get_token_count_for_slot(slot);
    }
    if (!Number.isInteger(slot) || slot < 0 || slot >= this._slotCount) return 0;
    const metaBase = slot * DEMF_META_STRIDE_U32;
    if ((this._metaTable[metaBase + META_FLAGS] & FLAG_ACTIVE) === 0) return 0;
    return this._metaTable[metaBase + META_TOKEN_COUNT];
  }

  clear(generationId: string | null = null): void {
    this._generationId = generationId;
    if (this.rustBackend) {
      this.rustBackend.clear(generationId);
      return;
    }
    this._slotCount = 0;
    this._activeCount = 0;
    this._blobUsedBytes = 0;
    this._deadUtf8Bytes = 0;
    this._totalTokens = 0;
    this.slotLookup.clear();
    this.freeSlots.length = 0;
    this._dfMap.clear();
    this._foldedDfMap.clear();
    this._foldedTokenIndex.clear();
    this._identifierIndex.clear();

    if (this._slotCapacity !== this.initialSlotCapacity) {
      this._slotCapacity = this.initialSlotCapacity;
      this._metaTable = new Uint32Array(this._slotCapacity * DEMF_META_STRIDE_U32);
      this._vectorMatrix = new Float32Array(this._slotCapacity * this.dimensions);
    } else {
      this._metaTable.fill(0);
      this._vectorMatrix.fill(0);
    }

    if (this._utf8Blob.byteLength !== this.initialBlobCapacity) {
      this._utf8Blob = new Uint8Array(this.initialBlobCapacity);
    }
  }

  hasRecord(source: string, id: string): boolean {
    if (this.rustBackend) {
      return this.rustBackend.has_record(source, id);
    }
    return this.slotLookup.has(makeRecordLookupKey(source, id));
  }

  getMemoryStats(): FlatKnowledgeIndexStats {
    if (this.rustBackend) {
      return JSON.parse(this.rustBackend.get_memory_stats_json()) as FlatKnowledgeIndexStats;
    }
    const metaTableBytes = this._metaTable.byteLength;
    const utf8BlobBytes = this._utf8Blob.byteLength;
    const vectorMatrixBytes = this._vectorMatrix.byteLength;
    return {
      format: 'DEMF',
      version: this.version,
      generationId: this._generationId,
      dimensions: this.dimensions,
      activeRecords: this._activeCount,
      slotCount: this._slotCount,
      slotCapacity: this._slotCapacity,
      metaTableBytes,
      utf8BlobBytes,
      utf8UsedBytes: this._blobUsedBytes,
      deadUtf8Bytes: this._deadUtf8Bytes,
      vectorMatrixBytes,
      totalBufferBytes: metaTableBytes + utf8BlobBytes + vectorMatrixBytes,
      totalTokens: this._totalTokens,
      avgDocLen: this.avgDocLen,
      vocabularySize: this._dfMap.size,
      identifierCount: this._identifierIndex.size,
    };
  }

  private ensureSlotCapacity(requiredSlots: number): void {
    if (requiredSlots <= this._slotCapacity) return;
    const nextSlots = nextPowerOfTwo(Math.max(requiredSlots, this._slotCapacity * 2));
    const nextMeta = new Uint32Array(nextSlots * DEMF_META_STRIDE_U32);
    if (this._slotCount > 0) {
      nextMeta.set(this._metaTable.subarray(0, this._slotCount * DEMF_META_STRIDE_U32));
    }
    this._metaTable = nextMeta;

    const nextVectors = new Float32Array(nextSlots * this.dimensions);
    if (this._slotCount > 0) {
      nextVectors.set(this._vectorMatrix.subarray(0, this._slotCount * this.dimensions));
    }
    this._vectorMatrix = nextVectors;
    this._slotCapacity = nextSlots;
  }

  private ensureBlobCapacity(additionalBytes: number): void {
    const required = this._blobUsedBytes + additionalBytes;
    if (required > MAX_UTF8_BLOB_BYTES) {
      throw new RangeError('Dung lượng utf8Blob DEMF v2 vượt quá giới hạn 32-bit.');
    }
    if (required <= this._utf8Blob.byteLength) return;
    const nextCapacity = Math.min(
      MAX_UTF8_BLOB_BYTES,
      nextPowerOfTwo(Math.max(required, this._utf8Blob.byteLength * 2)),
    );
    const grown = new Uint8Array(nextCapacity);
    if (this._blobUsedBytes > 0) {
      grown.set(this._utf8Blob.subarray(0, this._blobUsedBytes));
    }
    this._utf8Blob = grown;
  }

  private appendUtf8Field(text: string): { offset: number; byteLen: number } {
    if (!text) {
      return { offset: this._blobUsedBytes, byteLen: 0 };
    }
    // Worst-case UTF-8 expansion is 3 bytes per UTF-16 code unit.
    this.ensureBlobCapacity(text.length * 3);
    const offset = this._blobUsedBytes;
    const { read, written } = this.encoder.encodeInto(text, this._utf8Blob.subarray(offset));
    if (read < text.length) {
      const exact = this.encoder.encode(text);
      this.ensureBlobCapacity(exact.byteLength);
      const retryOffset = this._blobUsedBytes;
      this._utf8Blob.set(exact, retryOffset);
      this._blobUsedBytes = retryOffset + exact.byteLength;
      return { offset: retryOffset, byteLen: exact.byteLength };
    }
    this._blobUsedBytes = offset + written;
    return { offset, byteLen: written };
  }

  private decodeUtf8Field(offset: number, byteLen: number): string {
    if (byteLen === 0) return '';
    return this.decoder.decode(this._utf8Blob.subarray(offset, offset + byteLen));
  }

  private addDeadBytesForSlot(metaOffset: number): void {
    this._deadUtf8Bytes +=
      this._metaTable[metaOffset + META_ID_LEN] +
      this._metaTable[metaOffset + META_QUESTION_LEN] +
      this._metaTable[metaOffset + META_ANSWER_LEN] +
      this._metaTable[metaOffset + META_KEYWORDS_LEN] +
      this._metaTable[metaOffset + META_CATEGORY_LEN];
  }

  private copyActiveUtf8Slices(
    sourceMetaBase: number,
    targetMeta: Uint32Array,
    targetMetaBase: number,
    targetBlob: Uint8Array,
    writeCursor: number,
  ): number {
    const pairs: Array<[number, number]> = [
      [META_ID_OFFSET, META_ID_LEN],
      [META_QUESTION_OFFSET, META_QUESTION_LEN],
      [META_ANSWER_OFFSET, META_ANSWER_LEN],
      [META_KEYWORDS_OFFSET, META_KEYWORDS_LEN],
      [META_CATEGORY_OFFSET, META_CATEGORY_LEN],
    ];
    let cursor = writeCursor;
    for (let i = 0; i < pairs.length; i += 1) {
      const [offsetIdx, lenIdx] = pairs[i];
      const len = this._metaTable[sourceMetaBase + lenIdx];
      targetMeta[targetMetaBase + lenIdx] = len;
      if (len === 0) {
        targetMeta[targetMetaBase + offsetIdx] = cursor;
      } else {
        const oldOffset = this._metaTable[sourceMetaBase + offsetIdx];
        targetBlob.set(this._utf8Blob.subarray(oldOffset, oldOffset + len), cursor);
        targetMeta[targetMetaBase + offsetIdx] = cursor;
        cursor += len;
      }
    }
    targetMeta[targetMetaBase + META_FLAGS] = this._metaTable[sourceMetaBase + META_FLAGS];
    targetMeta[targetMetaBase + META_TOKEN_COUNT] = this._metaTable[sourceMetaBase + META_TOKEN_COUNT];
    return cursor;
  }

  private addSlotLexicalStats(
    slot: number,
    question: string,
    answer: string,
    packedKeywords: string,
  ): number {
    const lexicalText = buildSlotLexicalText(question, answer, packedKeywords);
    const tokens = tokenizeDemfText(lexicalText);
    const tokenCount = tokens.length;
    this._totalTokens += tokenCount;

    const uniqueTerms = new Set(tokens);
    for (const term of uniqueTerms) {
      this._dfMap.set(term, (this._dfMap.get(term) ?? 0) + 1);
    }

    const foldedKeywords = extractFoldedKeywordTokens(lexicalText);
    for (let i = 0; i < foldedKeywords.length; i += 1) {
      const kw = foldedKeywords[i];
      this._foldedDfMap.set(kw, (this._foldedDfMap.get(kw) ?? 0) + 1);
      let bucket = this._foldedTokenIndex.get(kw);
      if (!bucket) {
        bucket = new Set<number>();
        this._foldedTokenIndex.set(kw, bucket);
      }
      bucket.add(slot);
    }

    const identifiers = extractDocumentIdentifiers(lexicalText);
    for (let i = 0; i < identifiers.length; i += 1) {
      const ident = identifiers[i];
      let bucket = this._identifierIndex.get(ident);
      if (!bucket) {
        bucket = new Set<number>();
        this._identifierIndex.set(ident, bucket);
      }
      bucket.add(slot);
    }

    return tokenCount;
  }

  private removeSlotLexicalStats(slot: number): void {
    const metaBase = slot * DEMF_META_STRIDE_U32;
    const flags = this._metaTable[metaBase + META_FLAGS];
    if ((flags & FLAG_ACTIVE) === 0) return;

    const oldTokenCount = this._metaTable[metaBase + META_TOKEN_COUNT];
    this._totalTokens = Math.max(0, this._totalTokens - oldTokenCount);

    const oldQuestion = this.decodeUtf8Field(
      this._metaTable[metaBase + META_QUESTION_OFFSET],
      this._metaTable[metaBase + META_QUESTION_LEN],
    );
    const oldAnswer = this.decodeUtf8Field(
      this._metaTable[metaBase + META_ANSWER_OFFSET],
      this._metaTable[metaBase + META_ANSWER_LEN],
    );
    const oldKeywords = this.decodeUtf8Field(
      this._metaTable[metaBase + META_KEYWORDS_OFFSET],
      this._metaTable[metaBase + META_KEYWORDS_LEN],
    );

    const oldLexicalText = buildSlotLexicalText(oldQuestion, oldAnswer, oldKeywords);
    const uniqueOldTerms = new Set(tokenizeDemfText(oldLexicalText));
    for (const term of uniqueOldTerms) {
      const prevDf = this._dfMap.get(term) ?? 0;
      if (prevDf <= 1) {
        this._dfMap.delete(term);
      } else {
        this._dfMap.set(term, prevDf - 1);
      }
    }

    const oldFoldedKeywords = extractFoldedKeywordTokens(oldLexicalText);
    for (let i = 0; i < oldFoldedKeywords.length; i += 1) {
      const kw = oldFoldedKeywords[i];
      const prevDf = this._foldedDfMap.get(kw) ?? 0;
      if (prevDf <= 1) {
        this._foldedDfMap.delete(kw);
      } else {
        this._foldedDfMap.set(kw, prevDf - 1);
      }
      const bucket = this._foldedTokenIndex.get(kw);
      if (!bucket) continue;
      bucket.delete(slot);
      if (bucket.size === 0) {
        this._foldedTokenIndex.delete(kw);
      }
    }

    const oldIdentifiers = extractDocumentIdentifiers(oldLexicalText);
    for (let i = 0; i < oldIdentifiers.length; i += 1) {
      const ident = oldIdentifiers[i];
      const bucket = this._identifierIndex.get(ident);
      if (!bucket) continue;
      bucket.delete(slot);
      if (bucket.size === 0) {
        this._identifierIndex.delete(ident);
      }
    }
  }

  /**
   * Compacts both dead UTF-8 arena gaps and tombstoned slots/vectors in RAM,
   * reclaiming excess capacity down to the next power-of-2 size.
   */
  compact(): void {
    if (this.rustBackend) {
      this.rustBackend.compact();
      return;
    }
    if (this._activeCount === 0) {
      this.clear(this._generationId);
      return;
    }

    const nextSlotCapacity = Math.max(this.initialSlotCapacity, nextPowerOfTwo(this._activeCount));
    const liveBlobEstimate = Math.max(256, this._blobUsedBytes - this._deadUtf8Bytes);
    const nextBlobCapacity = Math.max(this.initialBlobCapacity, nextPowerOfTwo(liveBlobEstimate));

    const nextMeta = new Uint32Array(nextSlotCapacity * DEMF_META_STRIDE_U32);
    const nextBlob = new Uint8Array(nextBlobCapacity);
    const nextVectors = new Float32Array(nextSlotCapacity * this.dimensions);

    this.slotLookup.clear();
    this.freeSlots.length = 0;

    const slotRemap = new Map<number, number>();
    let nextSlot = 0;
    let blobCursor = 0;

    for (let oldSlot = 0; oldSlot < this._slotCount; oldSlot += 1) {
      const oldMetaBase = oldSlot * DEMF_META_STRIDE_U32;
      const flags = this._metaTable[oldMetaBase + META_FLAGS];
      if ((flags & FLAG_ACTIVE) === 0) continue;

      const newMetaBase = nextSlot * DEMF_META_STRIDE_U32;
      blobCursor = this.copyActiveUtf8Slices(oldMetaBase, nextMeta, newMetaBase, nextBlob, blobCursor);
      nextVectors.set(
        this._vectorMatrix.subarray(oldSlot * this.dimensions, (oldSlot + 1) * this.dimensions),
        nextSlot * this.dimensions,
      );

      const source = CODE_TO_SOURCE[flags & SOURCE_CODE_MASK] ?? 'learned';
      const id = this.decoder.decode(
        nextBlob.subarray(
          nextMeta[newMetaBase + META_ID_OFFSET],
          nextMeta[newMetaBase + META_ID_OFFSET] + nextMeta[newMetaBase + META_ID_LEN],
        ),
      );
      this.slotLookup.set(makeRecordLookupKey(source, id), nextSlot);
      slotRemap.set(oldSlot, nextSlot);
      nextSlot += 1;
    }

    for (const [ident, oldBucket] of this._identifierIndex.entries()) {
      const remappedBucket = new Set<number>();
      for (const oldSlot of oldBucket) {
        const mapped = slotRemap.get(oldSlot);
        if (mapped !== undefined) {
          remappedBucket.add(mapped);
        }
      }
      if (remappedBucket.size > 0) {
        this._identifierIndex.set(ident, remappedBucket);
      } else {
        this._identifierIndex.delete(ident);
      }
    }

    for (const [kw, oldBucket] of this._foldedTokenIndex.entries()) {
      const remappedBucket = new Set<number>();
      for (const oldSlot of oldBucket) {
        const mapped = slotRemap.get(oldSlot);
        if (mapped !== undefined) {
          remappedBucket.add(mapped);
        }
      }
      if (remappedBucket.size > 0) {
        this._foldedTokenIndex.set(kw, remappedBucket);
      } else {
        this._foldedTokenIndex.delete(kw);
      }
    }

    this._metaTable = nextMeta;
    this._utf8Blob = nextBlob;
    this._vectorMatrix = nextVectors;
    this._slotCapacity = nextSlotCapacity;
    this._slotCount = nextSlot;
    this._activeCount = nextSlot;
    this._blobUsedBytes = blobCursor;
    this._deadUtf8Bytes = 0;
  }

  private compactUtf8BlobIfNeeded(): void {
    const deadSlots = this._slotCount - this._activeCount;
    if (deadSlots >= COMPACT_DEAD_SLOT_MIN && deadSlots * 2 > this._slotCount) {
      this.compact();
      return;
    }
    if (
      this._deadUtf8Bytes < COMPACT_DEAD_BYTE_MIN ||
      this._deadUtf8Bytes * 2 <= this._blobUsedBytes
    ) {
      return;
    }
    const liveEstimate = Math.max(256, this._blobUsedBytes - this._deadUtf8Bytes);
    const nextBlob = new Uint8Array(Math.max(this.initialBlobCapacity, nextPowerOfTwo(liveEstimate)));
    let writeCursor = 0;

    for (let slot = 0; slot < this._slotCount; slot += 1) {
      const metaBase = slot * DEMF_META_STRIDE_U32;
      if ((this._metaTable[metaBase + META_FLAGS] & FLAG_ACTIVE) === 0) continue;
      writeCursor = this.copyActiveUtf8Slices(metaBase, this._metaTable, metaBase, nextBlob, writeCursor);
    }

    this._utf8Blob = nextBlob;
    this._blobUsedBytes = writeCursor;
    this._deadUtf8Bytes = 0;
  }

  private writeSlotFields(
    slot: number,
    id: string,
    source: string,
    question: string,
    answer: string,
    packedKeywords: string,
    categoryId: string,
    approved: boolean,
    embeddingInput: string,
    tokenCount: number,
  ): void {
    const sourceCode = SOURCE_TO_CODE[source];
    if (sourceCode === undefined) {
      throw new TypeError(`Nguồn kiến thức không hợp lệ cho DEMF v2: ${source}.`);
    }
    embedTextOfflineInto(
      embeddingInput,
      this._vectorMatrix,
      slot * this.dimensions,
      this.dimensions,
    );

    const metaBase = slot * DEMF_META_STRIDE_U32;
    const idSlice = this.appendUtf8Field(id);
    const questionSlice = this.appendUtf8Field(question);
    const answerSlice = this.appendUtf8Field(answer);
    const keywordsSlice = this.appendUtf8Field(packedKeywords);
    const categorySlice = this.appendUtf8Field(categoryId);

    this._metaTable[metaBase + META_ID_OFFSET] = idSlice.offset;
    this._metaTable[metaBase + META_ID_LEN] = idSlice.byteLen;
    this._metaTable[metaBase + META_QUESTION_OFFSET] = questionSlice.offset;
    this._metaTable[metaBase + META_QUESTION_LEN] = questionSlice.byteLen;
    this._metaTable[metaBase + META_ANSWER_OFFSET] = answerSlice.offset;
    this._metaTable[metaBase + META_ANSWER_LEN] = answerSlice.byteLen;
    this._metaTable[metaBase + META_KEYWORDS_OFFSET] = keywordsSlice.offset;
    this._metaTable[metaBase + META_KEYWORDS_LEN] = keywordsSlice.byteLen;
    this._metaTable[metaBase + META_CATEGORY_OFFSET] = categorySlice.offset;
    this._metaTable[metaBase + META_CATEGORY_LEN] = categorySlice.byteLen;
    this._metaTable[metaBase + META_FLAGS] =
      (sourceCode & SOURCE_CODE_MASK) |
      FLAG_ACTIVE |
      (approved ? FLAG_APPROVED : 0);
    this._metaTable[metaBase + META_TOKEN_COUNT] = tokenCount;
  }

  upsertRecord(record: FlatKnowledgeRecordInput): number {
    if (!record || typeof record.id !== 'string' || !record.id) {
      throw new TypeError('Bản ghi DEMF v2 phải có id hợp lệ.');
    }
    const source = typeof record.source === 'string' && record.source ? record.source : 'learned';
    assertValidKnowledgeSource(source);

    if (this.rustBackend) {
      const keywords = Array.isArray(record.keywords)
        ? record.keywords.filter((item): item is string => typeof item === 'string')
        : [];
      const aliases = Array.isArray(record.aliases)
        ? record.aliases.filter((item): item is string => typeof item === 'string')
        : [];
      return this.rustBackend.upsert_record_json(
        JSON.stringify({
          id: record.id,
          source,
          question: typeof record.question === 'string' ? record.question : '',
          answer: typeof record.answer === 'string' ? record.answer : '',
          keywords,
          aliases,
          categoryId: typeof record.categoryId === 'string' ? record.categoryId : null,
          category: typeof record.category === 'string' ? record.category : null,
          status: typeof record.status === 'string' ? record.status : null,
        }),
      );
    }

    const key = makeRecordLookupKey(source, record.id);
    const existingSlot = this.slotLookup.get(key);
    let slot: number;

    if (existingSlot !== undefined) {
      slot = existingSlot;
      this.removeSlotLexicalStats(slot);
      this.addDeadBytesForSlot(slot * DEMF_META_STRIDE_U32);
    } else if (this.freeSlots.length > 0) {
      slot = this.freeSlots.pop() as number;
      this.slotLookup.set(key, slot);
      this._activeCount += 1;
    } else {
      slot = this._slotCount;
      this.ensureSlotCapacity(slot + 1);
      this._slotCount += 1;
      this.slotLookup.set(key, slot);
      this._activeCount += 1;
    }

    const question = typeof record.question === 'string' ? record.question : '';
    const answer = typeof record.answer === 'string' ? record.answer : '';
    const packedKeywords = mergeKeywordStrings(record.keywords, record.aliases);
    const categoryId = extractRecordCategoryId(record.categoryId, record.category);
    const approved = isRecordApprovedStatus(record.status);
    const embeddingInput = buildRecordEmbeddingInput(
      question,
      answer,
      record.aliases,
      record.keywords,
    );
    const tokenCount = this.addSlotLexicalStats(slot, question, answer, packedKeywords);

    this.writeSlotFields(
      slot,
      record.id,
      source,
      question,
      answer,
      packedKeywords,
      categoryId,
      approved,
      embeddingInput,
      tokenCount,
    );
    this.compactUtf8BlobIfNeeded();
    return slot;
  }

  deleteRecord(source: string, id: string): boolean {
    if (!source || !id) return false;
    if (this.rustBackend) {
      return this.rustBackend.delete_record(source, id);
    }
    const key = makeRecordLookupKey(source, id);
    const slot = this.slotLookup.get(key);
    if (slot === undefined) return false;

    const metaBase = slot * DEMF_META_STRIDE_U32;
    this.removeSlotLexicalStats(slot);
    this.addDeadBytesForSlot(metaBase);
    this._metaTable[metaBase + META_FLAGS] = 0;
    this._metaTable[metaBase + META_TOKEN_COUNT] = 0;
    this._vectorMatrix.fill(0, slot * this.dimensions, (slot + 1) * this.dimensions);
    this.slotLookup.delete(key);
    this.freeSlots.push(slot);
    this._activeCount -= 1;
    if (this._activeCount === 0) {
      this.clear(this._generationId);
    } else {
      this.compactUtf8BlobIfNeeded();
    }
    return true;
  }

  loadFromSqlite(db: SqliteDatabase, generationId: string): number {
    if (typeof generationId !== 'string' || !generationId) {
      throw new TypeError('generationId không hợp lệ khi nạp DEMF v2.');
    }

    let totalRows = 0;
    const countStmt = db.prepare(
      'SELECT COUNT(*) AS total FROM knowledge_records WHERE generationId = ?',
    ) as unknown as CursorSqliteStatement;
    try {
      countStmt.bind([generationId]);
      if (countStmt.step()) {
        const countRow = countStmt.get({});
        totalRows = Math.max(0, Number(countRow?.total ?? 0));
      }
    } finally {
      countStmt.finalize();
    }

    this.clear(generationId);
    if (totalRows > 0) {
      this.ensureSlotCapacity(totalRows);
    }

    const rust = this.rustBackend;
    if (rust) {
      this._generationId = generationId;
      rust.bulk_load_begin(generationId, totalRows);
      const stmtRust = db.prepare(
        'SELECT source, id, record FROM knowledge_records WHERE generationId = ?',
      ) as unknown as CursorSqliteStatement;
      const useCol = typeof stmtRust.getString === 'function';
      const reused: Record<string, unknown> = {};
      const chunk: Array<{
        id: string;
        source: string;
        question: string;
        answer: string;
        keywords: string[];
        aliases: string[];
        categoryId: string | null;
        category: string | null;
        status: string | null;
      }> = [];
      const flushChunk = () => {
        if (chunk.length === 0) return;
        rust.bulk_load_json_chunk(JSON.stringify(chunk));
        chunk.length = 0;
      };
      try {
        stmtRust.bind([generationId]);
        while (stmtRust.step()) {
          let rowSource: string;
          let rowId: string;
          let recordJson: string;
          if (useCol) {
            rowSource = stmtRust.getString!(0) || '';
            rowId = stmtRust.getString!(1) || '';
            recordJson = stmtRust.getString!(2) || '{}';
          } else {
            const row = stmtRust.get(reused);
            rowSource = typeof row.source === 'string' ? row.source : '';
            rowId = typeof row.id === 'string' ? row.id : '';
            recordJson = typeof row.record === 'string' ? row.record : '{}';
          }
          if (!rowSource || !rowId || SOURCE_TO_CODE[rowSource] === undefined) continue;
          try {
            const parsed = JSON.parse(recordJson) as Record<string, unknown> | null;
            if (!parsed || typeof parsed !== 'object') continue;
            chunk.push({
              id: rowId,
              source: rowSource,
              question: typeof parsed.question === 'string' ? parsed.question : '',
              answer: typeof parsed.answer === 'string' ? parsed.answer : '',
              keywords: Array.isArray(parsed.keywords)
                ? parsed.keywords.filter((item): item is string => typeof item === 'string')
                : [],
              aliases: Array.isArray(parsed.aliases)
                ? parsed.aliases.filter((item): item is string => typeof item === 'string')
                : [],
              categoryId: typeof parsed.categoryId === 'string' ? parsed.categoryId : null,
              category: typeof parsed.category === 'string' ? parsed.category : null,
              status: typeof parsed.status === 'string' ? parsed.status : null,
            });
            if (chunk.length >= 512) flushChunk();
          } catch {
            continue;
          }
        }
        flushChunk();
      } finally {
        stmtRust.finalize();
      }
      return rust.count;
    }

    const stmt = db.prepare(
      'SELECT source, id, record FROM knowledge_records WHERE generationId = ?',
    ) as unknown as CursorSqliteStatement;
    const useColumnReader = typeof stmt.getString === 'function';
    const reusedRow: Record<string, unknown> = {};

    try {
      stmt.bind([generationId]);
      while (stmt.step()) {
        let rowSource: string;
        let rowId: string;
        let recordJson: string;

        if (useColumnReader) {
          rowSource = stmt.getString!(0) || '';
          rowId = stmt.getString!(1) || '';
          recordJson = stmt.getString!(2) || '{}';
        } else {
          const row = stmt.get(reusedRow);
          rowSource = typeof row.source === 'string' ? row.source : '';
          rowId = typeof row.id === 'string' ? row.id : '';
          recordJson = typeof row.record === 'string' ? row.record : '{}';
        }

        if (!rowSource || !rowId || SOURCE_TO_CODE[rowSource] === undefined) continue;

        let question = '';
        let answer = '';
        let packedKeywords = '';
        let categoryId = 'general';
        let approved = true;
        let embeddingInput = '';

        try {
          const parsed = JSON.parse(recordJson) as Record<string, unknown> | null;
          if (parsed && typeof parsed === 'object') {
            question = typeof parsed.question === 'string' ? parsed.question : '';
            answer = typeof parsed.answer === 'string' ? parsed.answer : '';
            packedKeywords = mergeKeywordStrings(parsed.keywords, parsed.aliases);
            categoryId = extractRecordCategoryId(parsed.categoryId, parsed.category);
            approved = isRecordApprovedStatus(parsed.status);
            embeddingInput = buildRecordEmbeddingInput(
              question,
              answer,
              parsed.aliases,
              parsed.keywords,
            );
          }
        } catch {
          continue;
        }

        const slot = this._slotCount;
        this.ensureSlotCapacity(slot + 1);
        this._slotCount += 1;
        this._activeCount += 1;
        this.slotLookup.set(makeRecordLookupKey(rowSource, rowId), slot);
        const tokenCount = this.addSlotLexicalStats(slot, question, answer, packedKeywords);

        this.writeSlotFields(
          slot,
          rowId,
          rowSource,
          question,
          answer,
          packedKeywords,
          categoryId,
          approved,
          embeddingInput,
          tokenCount,
        );
      }
    } finally {
      stmt.finalize();
    }

    return this._activeCount;
  }

  decodeSlot(slot: number): FlatIndexDecodedRecord | null {
    if (this.rustBackend) {
      const encoded = this.rustBackend.decode_slot_json(slot);
      if (!encoded) return null;
      return JSON.parse(encoded) as FlatIndexDecodedRecord;
    }
    if (!Number.isInteger(slot) || slot < 0 || slot >= this._slotCount) return null;
    const metaBase = slot * DEMF_META_STRIDE_U32;
    const flags = this._metaTable[metaBase + META_FLAGS];
    if ((flags & FLAG_ACTIVE) === 0) return null;

    const id = this.decodeUtf8Field(
      this._metaTable[metaBase + META_ID_OFFSET],
      this._metaTable[metaBase + META_ID_LEN],
    );
    const question = this.decodeUtf8Field(
      this._metaTable[metaBase + META_QUESTION_OFFSET],
      this._metaTable[metaBase + META_QUESTION_LEN],
    );
    const answer = this.decodeUtf8Field(
      this._metaTable[metaBase + META_ANSWER_OFFSET],
      this._metaTable[metaBase + META_ANSWER_LEN],
    );
    const packedKeywords = this.decodeUtf8Field(
      this._metaTable[metaBase + META_KEYWORDS_OFFSET],
      this._metaTable[metaBase + META_KEYWORDS_LEN],
    );
    const categoryId = this.decodeUtf8Field(
      this._metaTable[metaBase + META_CATEGORY_OFFSET],
      this._metaTable[metaBase + META_CATEGORY_LEN],
    ) || 'general';
    const source = CODE_TO_SOURCE[flags & SOURCE_CODE_MASK] ?? 'learned';
    const status = (flags & FLAG_APPROVED) !== 0 ? 'approved' : 'pending_review';

    return {
      id,
      source,
      question,
      answer,
      keywords: packedKeywords ? packedKeywords.split(KEYWORD_SEPARATOR) : [],
      categoryId,
      status,
    };
  }

  private computeSlotVectorScore(slot: number, unitQuery: Float32Array): number {
    const matrix = this._vectorMatrix;
    const dims = this.dimensions;
    const vecOffset = slot * dims;
    let dot = 0;
    if ((dims & 7) === 0) {
      for (let d = 0; d < dims; d += 8) {
        dot +=
          matrix[vecOffset + d] * unitQuery[d] +
          matrix[vecOffset + d + 1] * unitQuery[d + 1] +
          matrix[vecOffset + d + 2] * unitQuery[d + 2] +
          matrix[vecOffset + d + 3] * unitQuery[d + 3] +
          matrix[vecOffset + d + 4] * unitQuery[d + 4] +
          matrix[vecOffset + d + 5] * unitQuery[d + 5] +
          matrix[vecOffset + d + 6] * unitQuery[d + 6] +
          matrix[vecOffset + d + 7] * unitQuery[d + 7];
      }
    } else {
      for (let d = 0; d < dims; d += 1) {
        dot += matrix[vecOffset + d] * unitQuery[d];
      }
    }
    if (!Number.isFinite(dot)) return 0;
    if (dot >= 1) return 1;
    if (dot <= 0) return 0;
    return dot;
  }

  searchTopK(
    queryOrVector: string | Float32Array,
    {
      source = null,
      limit = 20,
      minScore = 0.05,
      approvedOnly = true,
    }: FlatIndexSearchOptions = {},
  ): FlatIndexSearchMatch[] {
    if (source !== null) assertValidKnowledgeSource(source);
    if (!Number.isInteger(limit) || limit < 1 || limit > 5000) {
      throw new RangeError('Giới hạn Top-K tìm kiếm DEMF v2 không hợp lệ.');
    }
    if (typeof minScore !== 'number' || !Number.isFinite(minScore) || minScore < -1 || minScore > 1) {
      throw new RangeError('Ngưỡng điểm minScore DEMF v2 không hợp lệ.');
    }
    if (this.rustBackend) {
      if (this.rustBackend.count === 0) return [];
      const rawJson = typeof queryOrVector === 'string'
        ? this.rustBackend.search_top_k_text_json(queryOrVector, source, limit, minScore, approvedOnly)
        : this.rustBackend.search_top_k_vector_json(queryOrVector, source, limit, minScore, approvedOnly);
      return JSON.parse(rawJson) as FlatIndexSearchMatch[];
    }
    if (this._activeCount === 0) return [];

    const isTextQuery = typeof queryOrVector === 'string';
    let queryVec: Float32Array;
    if (isTextQuery) {
      if (!queryOrVector.trim()) return [];
      queryVec = embedTextOffline(queryOrVector, this.dimensions);
    } else if (queryOrVector instanceof Float32Array) {
      if (queryOrVector.length !== this.dimensions) {
        throw new TypeError('Vector truy vấn không khớp số chiều DEMF v2.');
      }
      queryVec = queryOrVector;
    } else {
      throw new TypeError('Truy vấn DEMF v2 phải là chuỗi hoặc Float32Array.');
    }

    const unitQuery = tryNormalizeQueryVectorL2(queryVec);
    if (!unitQuery && !isTextQuery) return [];

    const sourceFilterCode = source === null ? -1 : SOURCE_TO_CODE[source];
    const stage1Limit = isTextQuery ? Math.max(DEMF_STAGE1_MIN_POOL, limit) : limit;
    const heapSlots = new Int32Array(stage1Limit);
    const heapScores = new Float64Array(stage1Limit);
    let heapSize = 0;

    const meta = this._metaTable;
    const slots = this._slotCount;
    const stage1MinVectorScore = isTextQuery ? -1 : minScore;
    const isSlotEligible = (slot: number): boolean => {
      const flags = meta[slot * DEMF_META_STRIDE_U32 + META_FLAGS];
      if ((flags & FLAG_ACTIVE) === 0) return false;
      if (approvedOnly && (flags & FLAG_APPROVED) === 0) return false;
      if (sourceFilterCode >= 0 && (flags & SOURCE_CODE_MASK) !== sourceFilterCode) return false;
      return true;
    };

    if (unitQuery) {
      for (let slot = 0; slot < slots; slot += 1) {
        if (!isSlotEligible(slot)) continue;

        const score = this.computeSlotVectorScore(slot, unitQuery);
        if (score < stage1MinVectorScore) continue;

        if (heapSize < stage1Limit) {
          heapSlots[heapSize] = slot;
          heapScores[heapSize] = score;
          siftUpMinHeap(heapSlots, heapScores, heapSize);
          heapSize += 1;
        } else if (score > heapScores[0]) {
          heapSlots[0] = slot;
          heapScores[0] = score;
          siftDownMinHeap(heapSlots, heapScores, heapSize);
        }
      }
    }

    if (!isTextQuery) {
      if (heapSize === 0) return [];
      const matches: FlatIndexSearchMatch[] = [];
      for (let i = 0; i < heapSize; i += 1) {
        const slot = heapSlots[i];
        const decoded = this.decodeSlot(slot);
        if (!decoded) continue;
        matches.push({
          slot,
          score: heapScores[i],
          vectorScore: heapScores[i],
          record: decoded,
        });
      }
      matches.sort((left, right) =>
        right.score - left.score ||
        left.record.source.localeCompare(right.record.source) ||
        left.record.id.localeCompare(right.record.id)
      );
      return matches;
    }

    // Stage 1 candidate pool: Top-30 cosine winners + exact identifier matches + folded Vietnamese keyword/BM25 rescue.
    const candidatePool = new Map<number, { vectorScore: number; matchedIdentifiers: string[] }>();
    for (let i = 0; i < heapSize; i += 1) {
      candidatePool.set(heapSlots[i], {
        vectorScore: heapScores[i],
        matchedIdentifiers: [],
      });
    }

    const queryIdentifiers = extractDocumentIdentifiers(queryOrVector);
    for (let i = 0; i < queryIdentifiers.length; i += 1) {
      const ident = queryIdentifiers[i];
      const matchedSlots = this._identifierIndex.get(ident);
      if (!matchedSlots) continue;
      for (const slot of matchedSlots) {
        if (!isSlotEligible(slot)) continue;

        const existing = candidatePool.get(slot);
        if (existing) {
          existing.matchedIdentifiers.push(ident);
        } else {
          candidatePool.set(slot, {
            vectorScore: unitQuery ? this.computeSlotVectorScore(slot, unitQuery) : 0,
            matchedIdentifiers: [ident],
          });
        }
      }
    }

    const keywordRescuedSlots = collectKeywordRescueSlots(
      queryOrVector,
      this._foldedTokenIndex,
      this._foldedDfMap,
      this._activeCount,
      Math.max(DEMF_STAGE1_KEYWORD_RESCUE_LIMIT, limit),
      isSlotEligible,
    );
    for (let i = 0; i < keywordRescuedSlots.length; i += 1) {
      const slot = keywordRescuedSlots[i];
      if (!candidatePool.has(slot)) {
        candidatePool.set(slot, {
          vectorScore: unitQuery ? this.computeSlotVectorScore(slot, unitQuery) : 0,
          matchedIdentifiers: [],
        });
      }
    }

    if (candidatePool.size === 0) return [];

    // Stage 2: decode ONLY the Stage 1 candidates and rerank with Global BM25 + Folded Keyword Overlap + Exact Phrase.
    const N = this._activeCount;
    const avgDocLen = N > 0 ? Math.max(1, this._totalTokens / N) : 1;
    const bm25Context = buildBm25QueryContext(queryOrVector, this._dfMap, N, this._foldedDfMap);

    const matches: FlatIndexSearchMatch[] = [];
    for (const [slot, candidateInfo] of candidatePool.entries()) {
      const decoded = this.decodeSlot(slot);
      if (!decoded) continue;
      const dl = meta[slot * DEMF_META_STRIDE_U32 + META_TOKEN_COUNT];
      const { bm25Raw, lexicalScore, questionCoverage, rareKeywordMatched } = scoreDocumentBm25Hybrid({
        queryText: queryOrVector,
        bm25Context,
        avgDocLen,
        question: decoded.question,
        answer: decoded.answer,
        keywords: decoded.keywords,
        docLengthOverride: dl,
        matchedIdentifiers: candidateInfo.matchedIdentifiers,
      });
      const vectorScore = candidateInfo.vectorScore;
      const baseCombined = DEMF_VECTOR_WEIGHT * vectorScore + DEMF_LEXICAL_WEIGHT * lexicalScore;
      const combined = unitQuery
        ? (rareKeywordMatched
            ? Math.max(baseCombined, DEMF_RARE_VECTOR_WEIGHT * vectorScore + DEMF_RARE_LEXICAL_WEIGHT * lexicalScore)
            : baseCombined)
        : lexicalScore;
      const finalScore = Number.isFinite(combined)
        ? Math.min(1, Math.max(0, combined))
        : 0;
      if (finalScore < minScore) continue;

      matches.push({
        slot,
        score: finalScore,
        vectorScore,
        lexicalScore,
        bm25Raw,
        matchedIdentifiers: candidateInfo.matchedIdentifiers.length > 0
          ? [...new Set(candidateInfo.matchedIdentifiers)]
          : undefined,
        questionCoverage,
        record: decoded,
      });
    }

    matches.sort((left, right) =>
      right.score - left.score ||
      (right.lexicalScore ?? 0) - (left.lexicalScore ?? 0) ||
      (right.vectorScore ?? 0) - (left.vectorScore ?? 0) ||
      left.record.source.localeCompare(right.record.source) ||
      left.record.id.localeCompare(right.record.id)
    );
    return matches.slice(0, limit);
  }

  rerankWithRust(
    generationId: string,
    query: string,
    baseResults: KnowledgeSearchResult[],
    source: string | null,
    limit: number,
    minScore: number,
  ): HybridKnowledgeSearchResult[] | null {
    if (!this.rustBackend) return null;
    const compactCandidates = baseResults.map((item) => ({
      id: String(item.record.id || ''),
      source: typeof item.record.source === 'string' ? item.record.source : 'learned',
      question: typeof item.record.question === 'string' ? item.record.question : '',
      answer: typeof item.record.answer === 'string' ? item.record.answer : '',
      keywords: Array.isArray(item.record.keywords)
        ? item.record.keywords.filter((kw): kw is string => typeof kw === 'string')
        : [],
      categoryId: typeof item.record.categoryId === 'string' ? item.record.categoryId : null,
      status: typeof item.record.status === 'string' ? item.record.status : null,
      score: Number.isFinite(item.score) ? item.score : 0,
      retrievalBackend: item.retrievalBackend ?? null,
    }));
    const rawJson = this.rustBackend.rerank_candidates_json(
      generationId,
      query,
      JSON.stringify(compactCandidates),
      source,
      limit,
      minScore,
    );
    const parsed = JSON.parse(rawJson) as Array<{
      id: string;
      source: string;
      generationId: string;
      question: string;
      answer: string;
      keywords: string[];
      categoryId: string;
      status: string;
      score: number;
      vectorScore: number;
      lexicalScore: number;
      bm25Raw: number;
      questionCoverage: number;
      matchedIdentifiers?: string[];
      retrievalBackend?: KnowledgeSearchResult['retrievalBackend'];
    }>;
    return parsed.map((row) => ({
      record: {
        id: row.id,
        source: row.source,
        generationId: row.generationId,
        question: row.question,
        answer: row.answer,
        keywords: row.keywords,
        vectorKeys: [],
        status: row.status,
        categoryId: row.categoryId,
      },
      score: row.score,
      vectorScore: row.vectorScore,
      lexicalScore: row.lexicalScore,
      bm25Raw: row.bm25Raw,
      questionCoverage: row.questionCoverage,
      ...(row.matchedIdentifiers?.length ? { matchedIdentifiers: row.matchedIdentifiers } : {}),
      ...(row.retrievalBackend ? { retrievalBackend: row.retrievalBackend } : {}),
    }));
  }
}

interface Bm25QueryContext {
  corpusSize: number;
  uniqueQueryTokens: string[];
  queryPhrase: string;
  foldedQueryPhrase: string;
  hasPhraseLength: boolean;
  idfMap: Map<string, number>;
  foldedIdfMap: Map<string, number>;
  foldedDfMap?: ReadonlyMap<string, number>;
}

function buildBm25QueryContext(
  queryText: string,
  dfMap: ReadonlyMap<string, number>,
  corpusSize: number,
  foldedDfMap?: ReadonlyMap<string, number>,
): Bm25QueryContext {
  const N = Math.max(1, corpusSize);
  const queryTokens = tokenizeDemfText(queryText);
  const uniqueQueryTokens = [...new Set(queryTokens)];
  const idfMap = new Map<string, number>();
  const foldedIdfMap = new Map<string, number>();
  for (let i = 0; i < uniqueQueryTokens.length; i += 1) {
    const qt = uniqueQueryTokens[i];
    const df = dfMap.get(qt) ?? 0;
    idfMap.set(qt, Math.log(1 + (N - df + 0.5) / (df + 0.5)));
    if (foldedDfMap) {
      const fqt = foldVietnameseText(qt);
      if (fqt && !foldedIdfMap.has(fqt)) {
        const fdf = foldedDfMap.get(fqt) ?? 0;
        foldedIdfMap.set(fqt, Math.log(1 + (N - fdf + 0.5) / (fdf + 0.5)));
      }
    }
  }
  const queryPhrase = queryTokens.join(' ');
  return {
    corpusSize: N,
    uniqueQueryTokens,
    queryPhrase,
    foldedQueryPhrase: foldVietnameseText(queryPhrase),
    hasPhraseLength: uniqueQueryTokens.length >= 2 || queryPhrase.length >= 5,
    idfMap,
    foldedIdfMap,
    foldedDfMap,
  };
}

function scoreDocumentBm25Hybrid({
  queryText,
  bm25Context,
  avgDocLen,
  question,
  answer,
  keywords,
  docLengthOverride = 0,
  matchedIdentifiers = [],
}: {
  queryText: string;
  bm25Context: Bm25QueryContext;
  avgDocLen: number;
  question: string;
  answer: string;
  keywords: string[];
  docLengthOverride?: number;
  matchedIdentifiers?: string[];
}): { bm25Raw: number; lexicalScore: number; questionCoverage: number; rareKeywordMatched: boolean } {
  const safeAvgDocLen = Number.isFinite(avgDocLen) && avgDocLen > 0 ? Math.max(1, avgDocLen) : 1;
  const packedKeywords = keywords.join(KEYWORD_SEPARATOR);
  const docTokens = tokenizeDemfText(buildSlotLexicalText(question, answer, packedKeywords));
  const effectiveDl = docLengthOverride > 0 ? docLengthOverride : Math.max(1, docTokens.length);

  const tfMap = new Map<string, number>();
  const foldedTfMap = new Map<string, number>();
  for (let i = 0; i < docTokens.length; i += 1) {
    const tok = docTokens[i];
    tfMap.set(tok, (tfMap.get(tok) ?? 0) + 1);
    const ftok = foldVietnameseText(tok);
    if (ftok) {
      foldedTfMap.set(ftok, (foldedTfMap.get(ftok) ?? 0) + 1);
    }
  }

  let bm25Raw = 0;
  let rareKeywordMatched = false;
  const normFactor = DEMF_BM25_K1 * (1 - DEMF_BM25_B + DEMF_BM25_B * (effectiveDl / safeAvgDocLen));
  const { corpusSize, uniqueQueryTokens, queryPhrase, foldedQueryPhrase, hasPhraseLength, idfMap, foldedIdfMap, foldedDfMap } = bm25Context;
  const rareDfCeiling = corpusSize >= DEMF_RARE_CORPUS_MIN_DOCS
    ? Math.max(2, Math.floor(corpusSize * 0.05))
    : 0;
  for (let i = 0; i < uniqueQueryTokens.length; i += 1) {
    const qt = uniqueQueryTokens[i];
    const fqt = foldVietnameseText(qt);
    const isFiller = DEMF_QUERY_FILLER_TOKENS.has(qt) || (fqt ? DEMF_QUERY_FILLER_TOKENS.has(fqt) : false);
    let tf = tfMap.get(qt) ?? 0;
    let idf = idfMap.get(qt) ?? 0;
    if (tf <= 0 && fqt && !isFiller) {
      tf = foldedTfMap.get(fqt) ?? 0;
      if (tf > 0) {
        idf = foldedIdfMap.get(fqt) ?? idf;
      }
    }
    if (tf <= 0 || idf <= 0) continue;
    if (rareDfCeiling > 0 && !isFiller && fqt && (foldedDfMap?.get(fqt) ?? Infinity) <= rareDfCeiling) {
      rareKeywordMatched = true;
    }
    const denominator = tf + normFactor;
    if (denominator > 0) {
      bm25Raw += idf * ((tf * (DEMF_BM25_K1 + 1)) / denominator);
    }
  }

  let phraseBonus = 0;
  if (hasPhraseLength) {
    const questionPhrase = tokenizeDemfText(question).join(' ');
    const foldedQuestionPhrase = foldVietnameseText(questionPhrase);
    const answerPhrase = tokenizeDemfText(answer).join(' ');
    const foldedAnswerPhrase = foldVietnameseText(answerPhrase);
    if (
      (questionPhrase && questionPhrase === queryPhrase) ||
      (foldedQuestionPhrase && foldedQuestionPhrase === foldedQueryPhrase)
    ) {
      phraseBonus += 2.5;
    } else if (
      (questionPhrase && questionPhrase.includes(queryPhrase)) ||
      (foldedQuestionPhrase && foldedQuestionPhrase.includes(foldedQueryPhrase))
    ) {
      phraseBonus += 1.5;
    } else if (
      (answerPhrase && answerPhrase.includes(queryPhrase)) ||
      (foldedAnswerPhrase && foldedAnswerPhrase.includes(foldedQueryPhrase))
    ) {
      phraseBonus += 0.8;
    }
  }

  if (matchedIdentifiers.length > 0) {
    const distinctIdents = new Set(matchedIdentifiers.map(foldVietnameseText));
    phraseBonus += 1.5 * Math.min(2, distinctIdents.size);
  }

  const totalRaw = Number.isFinite(bm25Raw + phraseBonus)
    ? Math.max(0, bm25Raw + phraseBonus)
    : 0;
  const lexicalScore = totalRaw > 0
    ? totalRaw / (totalRaw + DEMF_LEXICAL_SATURATION_K)
    : 0;

  return {
    bm25Raw: totalRaw,
    lexicalScore: Number.isFinite(lexicalScore) ? Math.min(1, Math.max(0, lexicalScore)) : 0,
    questionCoverage: computeQueryCoverage(queryText, question, answer, keywords),
    rareKeywordMatched,
  };
}

export const workerFlatIndex = new FlatKnowledgeIndexBuffer();

function ensureWorkerFlatIndexSynced(db: SqliteDatabase, generationId: string, force = false): FlatKnowledgeIndexBuffer {
  if (force || workerFlatIndex.generationId !== generationId) {
    workerFlatIndex.loadFromSqlite(db, generationId);
  }
  return workerFlatIndex;
}

function toGenerationKnowledgeRecord(decoded: FlatIndexDecodedRecord, generationId: string): GenerationKnowledgeRecord {
  return {
    id: decoded.id,
    source: decoded.source,
    generationId,
    question: decoded.question,
    answer: decoded.answer,
    keywords: decoded.keywords,
    vectorKeys: [],
    status: decoded.status,
    categoryId: decoded.categoryId,
  };
}

export interface HybridKnowledgeSearchResult extends KnowledgeSearchResult {
  vectorScore?: number;
  lexicalScore?: number;
  bm25Raw?: number;
  questionCoverage?: number;
  matchedIdentifiers?: string[];
}

function rerankResultsWithGlobalBm25(
  index: FlatKnowledgeIndexBuffer,
  generationId: string,
  query: string,
  baseResults: KnowledgeSearchResult[],
  {
    source = null,
    limit = 20,
    minScore = 0.05,
  }: {
    source?: string | null;
    limit?: number;
    minScore?: number;
  } = {},
): HybridKnowledgeSearchResult[] {
  if (index.isRustActive) {
    const rustReranked = index.rerankWithRust(generationId, query, baseResults, source, limit, minScore);
    if (rustReranked) return rustReranked;
  }
  const N = Math.max(index.count, baseResults.length, 1);
  const avgDocLen = index.avgDocLen > 0 ? index.avgDocLen : 20;
  const bm25Context = buildBm25QueryContext(query, index.dfMap, N, index.foldedDfMap);

  const candidateByKey = new Map<string, { record: GenerationKnowledgeRecord; vectorScore: number; matchedIdentifiers: string[]; retrievalBackend?: KnowledgeSearchResult['retrievalBackend'] }>();
  for (const item of baseResults) {
    const key = makeRecordLookupKey(String(item.record.source || 'learned'), String(item.record.id || ''));
    const v = Number.isFinite(item.score) ? Math.min(1, Math.max(0, item.score)) : 0;
    candidateByKey.set(key, {
      record: item.record,
      vectorScore: v,
      matchedIdentifiers: [],
      retrievalBackend: item.retrievalBackend,
    });
  }

  const queryIdentifiers = extractDocumentIdentifiers(query);
  for (let i = 0; i < queryIdentifiers.length; i += 1) {
    const ident = queryIdentifiers[i];
    const slots = index.identifierIndex.get(ident);
    if (!slots) continue;
    for (const slot of slots) {
      const decoded = index.decodeSlot(slot);
      if (!decoded || decoded.status !== 'approved') continue;
      if (source && decoded.source !== source) continue;
      const key = makeRecordLookupKey(decoded.source, decoded.id);
      const existing = candidateByKey.get(key);
      if (existing) {
        existing.matchedIdentifiers.push(ident);
      } else {
        candidateByKey.set(key, {
          record: toGenerationKnowledgeRecord(decoded, generationId),
          vectorScore: 0.45,
          matchedIdentifiers: [ident],
          retrievalBackend: 'demf-v2',
        });
      }
    }
  }

  const keywordRescuedSlots = collectKeywordRescueSlots(
    query,
    index.foldedTokenIndex,
    index.foldedDfMap,
    index.count,
    Math.max(DEMF_STAGE1_KEYWORD_RESCUE_LIMIT, limit),
    (slot) => {
      const decoded = index.decodeSlot(slot);
      if (!decoded || decoded.status !== 'approved') return false;
      return !source || decoded.source === source;
    },
  );
  for (let i = 0; i < keywordRescuedSlots.length; i += 1) {
    const decoded = index.decodeSlot(keywordRescuedSlots[i]);
    if (!decoded || decoded.status !== 'approved') continue;
    if (source && decoded.source !== source) continue;
    const key = makeRecordLookupKey(decoded.source, decoded.id);
    if (!candidateByKey.has(key)) {
      candidateByKey.set(key, {
        record: toGenerationKnowledgeRecord(decoded, generationId),
        vectorScore: 0,
        matchedIdentifiers: [],
        retrievalBackend: 'demf-v2',
      });
    }
  }

  const reranked: HybridKnowledgeSearchResult[] = [];
  for (const entry of candidateByKey.values()) {
    const rec = entry.record;
    const kw = Array.isArray(rec.keywords) ? rec.keywords.filter((item): item is string => typeof item === 'string') : [];
    const { bm25Raw, lexicalScore, questionCoverage, rareKeywordMatched } = scoreDocumentBm25Hybrid({
      queryText: query,
      bm25Context,
      avgDocLen,
      question: String(rec.question || ''),
      answer: String(rec.answer || ''),
      keywords: kw,
      matchedIdentifiers: entry.matchedIdentifiers,
    });
    const baseCombined = DEMF_VECTOR_WEIGHT * entry.vectorScore + DEMF_LEXICAL_WEIGHT * lexicalScore;
    const combined = entry.vectorScore > 0
      ? (rareKeywordMatched
          ? Math.max(baseCombined, DEMF_RARE_VECTOR_WEIGHT * entry.vectorScore + DEMF_RARE_LEXICAL_WEIGHT * lexicalScore)
          : baseCombined)
      : lexicalScore;
    const finalScore = Number.isFinite(combined) ? Math.min(1, Math.max(0, combined)) : 0;
    if (finalScore < minScore) continue;

    reranked.push({
      record: rec,
      score: finalScore,
      vectorScore: entry.vectorScore,
      lexicalScore,
      bm25Raw,
      questionCoverage,
      ...(entry.matchedIdentifiers.length > 0 ? { matchedIdentifiers: [...new Set(entry.matchedIdentifiers)] } : {}),
      retrievalBackend: entry.retrievalBackend,
    });
  }

  reranked.sort((left, right) =>
    right.score - left.score ||
    (right.lexicalScore ?? 0) - (left.lexicalScore ?? 0) ||
    (right.vectorScore ?? 0) - (left.vectorScore ?? 0)
  );
  return reranked.slice(0, limit);
}

function searchVectorsWithFlatIndex(
  db: SqliteDatabase,
  generationId: string,
  query: string,
  {
    source = null,
    limit = 20,
    minScore = 0.05,
  }: {
    source?: string | null;
    limit?: number;
    minScore?: number;
  } = {},
): HybridKnowledgeSearchResult[] {
  const index = ensureWorkerFlatIndexSynced(db, generationId);
  const topMatches = index.searchTopK(query, {
    source,
    limit,
    minScore,
    approvedOnly: true,
  });
  return topMatches.map((match) => ({
    record: toGenerationKnowledgeRecord(match.record, generationId),
    score: match.score,
    vectorScore: match.vectorScore,
    lexicalScore: match.lexicalScore,
    bm25Raw: match.bm25Raw,
    questionCoverage: match.questionCoverage,
    ...(match.matchedIdentifiers ? { matchedIdentifiers: match.matchedIdentifiers } : {}),
    retrievalBackend: 'demf-v2',
  }));
}

async function searchKnowledgeVectorsAccelerated(
  query: string,
  options: {
    source?: string | null;
    limit?: number;
    candidateLimit?: number;
    minScore?: number;
  } = {},
): Promise<HybridKnowledgeSearchResult[]> {
  if (typeof query !== 'string' || !query.trim()) return [];
  const {
    source = null,
    limit = 20,
    candidateLimit = 500,
    minScore = 0.05,
  } = options;
  if (source !== null) assertValidKnowledgeSource(source);
  if (
    !Number.isInteger(limit) || limit < 1 || limit > 200 ||
    !Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 5000 ||
    typeof minScore !== 'number' || minScore < -1 || minScore > 1
  ) {
    throw new RangeError('Tham số tìm kiếm vector không hợp lệ.');
  }
  const db = await requireSqliteKnowledgeDb();
  const { generationId } = sqliteEnsureActiveGeneration(db);
  const pretrained = shouldUseOfflineEmbeddingOnly()
    ? null
    : await sqliteSearchPretrainedKnowledgeVectors(db, generationId, query, {
        source,
        limit: Math.max(DEMF_STAGE1_MIN_POOL, limit),
        candidateLimit,
        minScore: -1,
      });
  if (pretrained?.length) {
    const index = ensureWorkerFlatIndexSynced(db, generationId);
    return rerankResultsWithGlobalBm25(index, generationId, query, pretrained, {
      source,
      limit,
      minScore,
    });
  }
  return searchVectorsWithFlatIndex(db, generationId, query, {
    source,
    limit,
    minScore,
  });
}

async function searchHybridDetailedAccelerated(
  query: string,
  options: {
    source?: string | null;
    maxCandidates?: number;
    limitPerTerm?: number;
    maxIndexedTerms?: number;
    minScore?: number;
    pretrainedQueryVector?: Float32Array | null;
  } = {},
): Promise<{ candidates: GenerationKnowledgeRecord[]; vectorResults: HybridKnowledgeSearchResult[] }> {
  const {
    source = null,
    maxCandidates = 1200,
    limitPerTerm = 120,
    maxIndexedTerms = 6,
    minScore = 0.05,
    pretrainedQueryVector = null,
  } = options;
  if (source !== null) assertValidKnowledgeSource(source);
  if (!Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 10000) {
    throw new RangeError('Giới hạn ứng viên tìm kiếm kết hợp không hợp lệ.');
  }
  const db = await requireSqliteKnowledgeDb();
  const { generationId } = sqliteEnsureActiveGeneration(db);
  const vectorLimit = Math.min(200, maxCandidates);
  const lexicalLimit = Math.max(1, maxCandidates - vectorLimit);
  const candidateLimit = Math.min(1000, Math.max(limitPerTerm, vectorLimit));

  const lexical = typeof query === 'string' && query.trim()
    ? sqliteSearchCandidates(db, generationId, query, {
        source,
        maxCandidates: lexicalLimit,
        limitPerTerm,
        maxIndexedTerms,
      })
    : [];

  const pretrained = pretrainedQueryVector instanceof Float32Array
    ? sqliteSearchPretrainedVectors(db, generationId, pretrainedQueryVector, {
        source,
        limit: Math.max(DEMF_STAGE1_MIN_POOL, vectorLimit),
        candidateLimit,
        minScore: -1,
      })
    : (!shouldUseOfflineEmbeddingOnly() && sqliteGetPretrainedEmbeddingMetadata(db)?.ready
      ? await sqliteSearchPretrainedKnowledgeVectors(db, generationId, query, {
          source,
          limit: Math.max(DEMF_STAGE1_MIN_POOL, vectorLimit),
          candidateLimit,
          minScore: -1,
        })
      : null);

  const vectorResults: HybridKnowledgeSearchResult[] = pretrained?.length
    ? rerankResultsWithGlobalBm25(
        ensureWorkerFlatIndexSynced(db, generationId),
        generationId,
        query,
        pretrained,
        { source, limit: vectorLimit, minScore },
      )
    : searchVectorsWithFlatIndex(db, generationId, query, {
        source,
        limit: vectorLimit,
        minScore,
      });

  const candidates = mergeHybridRankedCandidates(vectorResults, lexical, maxCandidates);
  return { candidates, vectorResults };
}

async function searchHybridCandidatesAccelerated(
  query: string,
  options: {
    source?: string | null;
    maxCandidates?: number;
    limitPerTerm?: number;
    maxIndexedTerms?: number;
    minScore?: number;
    pretrainedQueryVector?: Float32Array | null;
  } = {},
): Promise<GenerationKnowledgeRecord[]> {
  const { candidates } = await searchHybridDetailedAccelerated(query, options);
  return candidates;
}

async function syncWorkerFlatIndexAfterMutation(
  fn: string,
  preparedArgs: unknown[],
  result: unknown,
): Promise<void> {
  const db = await requireSqliteKnowledgeDb().catch(() => null);
  if (!db) return;

  if (fn === 'deleteKnowledgeDatabase' || fn === 'sqlitePurgeAllData') {
    workerFlatIndex.clear();
    return;
  }

  if (
    fn === 'replaceKnowledgeSource' ||
    fn === 'replaceAllCustomKnowledge' ||
    fn === 'replaceAllLearnedKnowledge' ||
    fn === 'replaceKnowledgePack' ||
    fn === 'removeKnowledgePack' ||
    fn === 'sqliteReplaceKnowledgeSource' ||
    fn === 'sqliteReplaceKnowledgePack' ||
    fn === 'sqliteRemoveKnowledgePack' ||
    fn === 'rollbackActiveGeneration' ||
    fn === 'switchActiveGenerationSqlite' ||
    fn === 'restoreKnowledgeStreamToGeneration' ||
    fn === 'commitStagedKnowledgeRestore' ||
    fn === 'clearPretrainedEmbeddingIndex' ||
    fn === 'sqliteClearPretrainedEmbeddingIndex' ||
    fn === 'rebuildPretrainedEmbeddingIndex' ||
    fn === 'sqliteRebuildPretrainedEmbeddingIndex'
  ) {
    workerFlatIndex.clear();
    return;
  }

  const activeGenId = knowledgeStoreModule.sqliteActiveGenerationId(db);
  if (!activeGenId) {
    return;
  }

  if (
    fn === 'putKnowledgeRecord' ||
    fn === 'saveLearnedKnowledgeRecord' ||
    fn === 'sqlitePutKnowledgeRecord'
  ) {
    if (workerFlatIndex.generationId !== activeGenId) {
      ensureWorkerFlatIndexSynced(db, activeGenId, true);
      return;
    }
    if (result && typeof result === 'object' && typeof (result as UnknownRecord).id === 'string') {
      workerFlatIndex.upsertRecord(result as unknown as FlatKnowledgeRecordInput);
    }
    return;
  }

  if (workerFlatIndex.generationId !== activeGenId) {
    return;
  }

  if (
    fn === 'resolveKnowledgeReviewProposal' ||
    fn === 'resolveLearnedKnowledgeReview' ||
    fn === 'sqliteResolveKnowledgeReviewProposal'
  ) {
    const resolution = result as { status?: string; record?: FlatKnowledgeRecordInput } | null | undefined;
    if (resolution?.status === 'accepted' && resolution.record) {
      workerFlatIndex.upsertRecord(resolution.record);
    }
    return;
  }

  if (fn === 'deleteKnowledgeRecord' || fn === 'removeLearnedKnowledgeRecord' || fn === 'sqliteDeleteKnowledgeRecord') {
    if (fn === 'deleteKnowledgeRecord') {
      const id = typeof preparedArgs[0] === 'string' ? preparedArgs[0] : '';
      const opts = (preparedArgs[1] && typeof preparedArgs[1] === 'object' ? preparedArgs[1] : {}) as UnknownRecord;
      const source = typeof opts.source === 'string' ? opts.source : 'learned';
      if (id) workerFlatIndex.deleteRecord(source, id);
    } else if (fn === 'removeLearnedKnowledgeRecord') {
      const id = typeof preparedArgs[0] === 'string' ? preparedArgs[0] : '';
      if (id) workerFlatIndex.deleteRecord('learned', id);
    } else {
      const source = typeof preparedArgs[0] === 'string' ? preparedArgs[0] : '';
      const id = typeof preparedArgs[1] === 'string' ? preparedArgs[1] : '';
      if (source && id) workerFlatIndex.deleteRecord(source, id);
    }
    return;
  }

  if (fn === 'putKnowledgeRecords' || fn === 'putKnowledgeRecordsSqlite') {
    const rawRecords = preparedArgs[0];
    const opts = (preparedArgs[1] && typeof preparedArgs[1] === 'object' ? preparedArgs[1] : {}) as UnknownRecord;
    const defaultSource = typeof opts.source === 'string' && opts.source ? opts.source : 'pack';
    const policy = typeof opts.conflictPolicy === 'string' ? opts.conflictPolicy : 'replace';
    if (Array.isArray(rawRecords) && rawRecords.length <= 250 && policy === 'replace') {
      for (const item of rawRecords) {
        if (item && typeof item === 'object' && typeof (item as UnknownRecord).id === 'string') {
          const rec = item as FlatKnowledgeRecordInput;
          workerFlatIndex.upsertRecord({
            ...rec,
            source: typeof rec.source === 'string' && rec.source ? rec.source : defaultSource,
          });
        }
      }
    } else {
      workerFlatIndex.clear();
    }
  }
}

const isDedicatedWorkerEnv =
  typeof self !== 'undefined' && typeof self.addEventListener === 'function';

let wasmRuntimeReadyPromise: Promise<void> | null = null;

function ensureWasmRuntimeReady(): Promise<void> {
  if (!isDedicatedWorkerEnv) return Promise.resolve();
  wasmRuntimeReadyPromise ??= loadDemiWasm().then((wasm) => {
    installWasmEngines(wasm);
    if (wasm?.DemiFlatIndex) {
      workerFlatIndex.enableRustBackend(wasm.DemiFlatIndex, getDemiWasmMemory());
    } else {
      workerFlatIndex.disableRustBackend();
    }
  }).catch((error) => {
    // Never leave RPC callers hanging: WASM-dependent calls fail per-request
    // with their own errors, while pure-SQL db-invoke paths stay usable.
    console.error('Demi WASM không khởi tạo được trong worker tìm kiếm.', error);
  });
  return wasmRuntimeReadyPromise;
}

// ---------------------------------------------------------------------------
// SQLite RPC host.
//
// This worker owns the OPFS-backed SQLite store (createSyncAccessHandle only
// exists inside workers). The browser main thread proxies every knowledgeDatabase
// / knowledgeBackup call here via {type:'db-invoke'|'db-store-invoke'} messages;
// stream-producing exports use the pull-based db-stream-* protocol so
// ReadableStream results never cross postMessage.
// ---------------------------------------------------------------------------

const RPC_MODULES: Record<string, Record<string, unknown>> = {
  knowledgeDatabase: knowledgeStoreModule as unknown as Record<string, unknown>,
  knowledgeBackup: knowledgeStoreModule as unknown as Record<string, unknown>,
};

const rpcStreamReaders = new Map<number, ReadableStreamDefaultReader<unknown>>();

function serializeRpcError(error: unknown): UnknownRecord {
  const record = (error && typeof error === 'object' ? error : {}) as Record<string, unknown>;
  return {
    name: typeof record.name === 'string' ? record.name : 'Error',
    message: typeof record.message === 'string' ? record.message : String(error),
    code: typeof record.code === 'string' ? record.code : undefined,
    stack: typeof record.stack === 'string' ? record.stack : undefined,
  };
}

type RpcCallbackFactory = (index: number) => (...callbackArgs: unknown[]) => void;

function makeRpcCallbackFactory(channelId: number, useStreamId: boolean, channel: unknown): RpcCallbackFactory {
  return (index: number) => (...callbackArgs: unknown[]) => {
    postWorkerMessage(
      useStreamId
        ? { streamId: channelId, cb: index, data: callbackArgs[0], channel }
        : { requestId: channelId, cb: index, data: callbackArgs[0], channel },
    );
  };
}

async function resolveRpcCallable(
  moduleName: string | undefined,
  store: boolean,
  fn: string,
): Promise<{ callable: (...args: unknown[]) => unknown }> {
  if (store) {
    const db = await requireSqliteKnowledgeDb();
    const target = (knowledgeStoreModule as unknown as Record<string, unknown>)[fn];
    if (typeof target !== 'function') {
      throw new Error(`Thao tác kho kiến thức không hợp lệ: ${fn}.`);
    }
    return {
      callable: (target as (database: unknown, ...args: unknown[]) => unknown).bind(null, db),
    };
  }
  const moduleRecord = RPC_MODULES[String(moduleName || 'knowledgeDatabase')];
  if (!moduleRecord) {
    throw new Error(`Module kho kiến thức không hợp lệ: ${String(moduleName)}.`);
  }
  const target = moduleRecord[fn];
  if (typeof target !== 'function') {
    throw new Error(`Thao tác kho kiến thức không hợp lệ: ${fn}.`);
  }
  return { callable: target as (...args: unknown[]) => unknown };
}

async function handleDbInvoke(message: UnknownRecord) {
  const requestId = message.requestId as number;
  const fn = String(message.fn || '');
  const args = Array.isArray(message.args) ? message.args : [];
  try {
    const preparedArgs = deserializeRpcArgs(args, makeRpcCallbackFactory(requestId, false, message.channel));
    const isKnowledgeDbCall = message.store !== true &&
      String(message.module || 'knowledgeDatabase') === 'knowledgeDatabase';

    let result: unknown;
    if (isKnowledgeDbCall && fn === 'searchKnowledgeVectors') {
      result = await searchKnowledgeVectorsAccelerated(
        preparedArgs[0] as string,
        (preparedArgs[1] as UnknownRecord | undefined) ?? {},
      );
    } else if (isKnowledgeDbCall && fn === 'searchKnowledgeHybridCandidates') {
      result = await searchHybridCandidatesAccelerated(
        preparedArgs[0] as string,
        (preparedArgs[1] as UnknownRecord | undefined) ?? {},
      );
    } else {
      const { callable } = await resolveRpcCallable(
        message.module as string | undefined,
        message.store === true,
        fn,
      );
      result = await callable(...preparedArgs);
      await syncWorkerFlatIndexAfterMutation(fn, preparedArgs, result);
    }
    postWorkerMessage({ requestId, channel: message.channel, result });
  } catch (error) {
    postWorkerMessage({ requestId, channel: message.channel, error: serializeRpcError(error) });
  }
}

async function handleDbStreamOpen(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const fn = String(message.fn || '');
  const args = Array.isArray(message.args) ? message.args : [];
  try {
    const { callable } = await resolveRpcCallable(
      message.module as string | undefined,
      message.store === true,
      fn,
    );
    const preparedArgs = deserializeRpcArgs(args, makeRpcCallbackFactory(streamId, true, message.channel));
    const result = await callable(...preparedArgs);
    if (!(result instanceof ReadableStream)) {
      throw new TypeError(`Thao tác ${fn} không trả về ReadableStream.`);
    }
    rpcStreamReaders.set(streamId, result.getReader());
    postWorkerMessage({ streamId, channel: message.channel, ready: true });
  } catch (error) {
    postWorkerMessage({ streamId, channel: message.channel, error: serializeRpcError(error) });
  }
}

async function handleDbStreamNext(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const reader = rpcStreamReaders.get(streamId);
  if (!reader) {
    postWorkerMessage({ streamId, channel: message.channel, error: { name: 'Error', message: `Luồng ${streamId} không tồn tại.` } });
    return;
  }
  try {
    const { done, value } = await reader.read();
    if (done) {
      rpcStreamReaders.delete(streamId);
      postWorkerMessage({ streamId, channel: message.channel, done: true });
    } else {
      postWorkerMessage({ streamId, channel: message.channel, chunk: value });
    }
  } catch (error) {
    rpcStreamReaders.delete(streamId);
    postWorkerMessage({ streamId, channel: message.channel, error: serializeRpcError(error) });
  }
}

function handleDbStreamCancel(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const reader = rpcStreamReaders.get(streamId);
  rpcStreamReaders.delete(streamId);
  if (reader) {
    void reader.cancel().catch((error: unknown) => {
      console.info('Demi: không thể hủy luồng RPC kho kiến thức.', error);
    });
  }
}

async function handleDbRequest(message: UnknownRecord) {
  switch (message.type) {
    case 'db-invoke':
      await handleDbInvoke(message);
      return;
    case 'db-stream-open':
      await handleDbStreamOpen(message);
      return;
    case 'db-stream-next':
      await handleDbStreamNext(message);
      return;
    case 'db-stream-cancel':
      handleDbStreamCancel(message);
      return;
    default:
      return;
  }
}

type WorkerRpcRole = 'unknown' | 'leader' | 'follower' | 'standalone';

interface RemoteRpcRoute {
  clientId: string;
  rpcId: number | null;
  sourceId: number;
  sourceType: 'request' | 'stream';
  channel: unknown;
}

interface PendingRemoteRpc {
  message: UnknownRecord;
  timer: ReturnType<typeof setTimeout>;
}

const OPFS_RPC_CHANNEL_NAME = 'demi-opfs-rpc';
const OPFS_RPC_TIMEOUT_MS = 30_000;
const OPFS_PROMOTION_INTERVAL_MS = 1_000;
const OPFS_WORKER_ID = `${Date.now()}-${Math.random()}`;
let opfsRpcChannel: BroadcastChannel | null = null;
let opfsRpcRole: WorkerRpcRole = 'unknown';
let opfsRpcRolePromise: Promise<WorkerRpcRole> | null = null;
let opfsPromotionTimer: ReturnType<typeof setInterval> | null = null;
let opfsPromotionPromise: Promise<void> | null = null;
let nextRemoteRpcId = 0;
let nextInternalRequestId = Number.MAX_SAFE_INTEGER - 1;
const remoteRequestRoutes = new Map<number, RemoteRpcRoute>();
const remoteStreamRoutes = new Map<number, RemoteRpcRoute>();
const remoteStreamIds = new Map<string, number>();
const pendingRemoteRpcs = new Map<number, PendingRemoteRpc>();

function isRecord(value: unknown): value is UnknownRecord {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function createRemoteStreamKey(clientId: string, streamId: number): string {
  return `${clientId}:${streamId}`;
}

export function createOpfsRpcRequestEnvelope(
  from: string,
  rpcId: number,
  message: UnknownRecord,
): UnknownRecord {
  return { kind: 'rpc-request', from, rpcId, message };
}

export function createOpfsRpcResponseEnvelope(
  from: string,
  to: string,
  rpcId: number,
  message: UnknownRecord,
): UnknownRecord {
  return { kind: 'rpc-response', from, to, rpcId, message };
}

function postRpcResponse(route: RemoteRpcRoute, message: UnknownRecord): void {
  if (route.rpcId === null) return;
  const forwardedMessage = {
    ...message,
    channel: route.channel,
    ...(route.sourceType === 'request'
      ? { requestId: route.sourceId }
      : { streamId: route.sourceId }),
  };
  try {
    opfsRpcChannel?.postMessage(
      createOpfsRpcResponseEnvelope(OPFS_WORKER_ID, route.clientId, route.rpcId, forwardedMessage),
    );
  } catch (error) {
    console.error('Demi: không thể gửi phản hồi RPC OPFS.', error);
  }
}

function isFinalWorkerResponse(message: UnknownRecord): boolean {
  if (typeof message.cb === 'number' || 'progress' in message) return false;
  return 'result' in message || 'error' in message ||
    message.ready === true || message.done === true || 'chunk' in message;
}

function postWorkerMessage(message: UnknownRecord): void {
  const requestId = typeof message.requestId === 'number' ? message.requestId : null;
  const streamId = typeof message.streamId === 'number' ? message.streamId : null;
  const requestRoute = requestId === null ? undefined : remoteRequestRoutes.get(requestId);
  const streamRoute = requestRoute || streamId === null
    ? undefined
    : remoteStreamRoutes.get(streamId);
  const route = requestRoute ?? streamRoute;
  if (!route) {
    self.postMessage(message);
    return;
  }
  if (!opfsRpcChannel) {
    console.info('Demi: không thể gửi phản hồi RPC vì BroadcastChannel đã đóng.');
    return;
  }

  postRpcResponse(route, message);
  if (requestRoute && requestId !== null && isFinalWorkerResponse(message)) {
    remoteRequestRoutes.delete(requestId);
  } else if (streamRoute && message.ready === true) {
    streamRoute.rpcId = null;
  } else if (streamRoute && (message.done === true || message.error !== undefined)) {
    if (streamId !== null) remoteStreamRoutes.delete(streamId);
    remoteStreamIds.delete(createRemoteStreamKey(route.clientId, route.sourceId));
  } else if (streamRoute && 'chunk' in message) {
    streamRoute.rpcId = null;
  }
}

function sendFollowerError(message: UnknownRecord, error: unknown): void {
  const requestId = typeof message.requestId === 'number' ? message.requestId : null;
  const streamId = typeof message.streamId === 'number' ? message.streamId : null;
  const serialized = typeof message.type === 'string' && message.type.startsWith('db-')
    ? serializeRpcError(error)
    : formatErrorMessage(error, 'Không thể xử lý yêu cầu kho kiến thức.');
  if (requestId !== null) {
    self.postMessage({ requestId, channel: message.channel, error: serialized });
  } else if (streamId !== null) {
    self.postMessage({ streamId, channel: message.channel, error: serialized });
  }
}

function rejectPendingRemoteRpcs(error: Error): void {
  for (const [rpcId, pending] of pendingRemoteRpcs) {
    clearTimeout(pending.timer);
    pendingRemoteRpcs.delete(rpcId);
    sendFollowerError(pending.message, error);
  }
}

function clearOpfsPromotionTimer(): void {
  if (opfsPromotionTimer !== null) {
    clearInterval(opfsPromotionTimer);
    opfsPromotionTimer = null;
  }
}

function becomeOpfsLeader(): void {
  opfsRpcRole = 'leader';
  opfsRpcRolePromise = Promise.resolve('leader');
  clearOpfsPromotionTimer();
  rejectPendingRemoteRpcs(
    Object.assign(new Error('Leader OPFS trước đó đã đóng; lệnh đang thực hiện không được gửi lại để tránh ghi trùng.'), {
      code: 'OPFS_LEADER_CHANGED',
    }),
  );
}

async function attemptOpfsPromotion(): Promise<void> {
  if (opfsRpcRole !== 'follower' || opfsPromotionPromise) return;
  opfsPromotionPromise = (async () => {
    knowledgeStoreModule.resetUnavailableSqliteKnowledgeDb();
    await knowledgeStoreModule.initSqliteKnowledgeDb();
    const mode = knowledgeStoreModule.getSqliteKnowledgeStorageMode();
    if (mode === 'opfs') {
      becomeOpfsLeader();
    } else if (mode !== 'follower') {
      opfsRpcRole = 'standalone';
      opfsRpcRolePromise = Promise.resolve('standalone');
      clearOpfsPromotionTimer();
      rejectPendingRemoteRpcs(
        new Error('Không thể khôi phục Leader OPFS; kết nối đang thực hiện đã bị gián đoạn.'),
      );
    }
  })().finally(() => {
    opfsPromotionPromise = null;
  });
  await opfsPromotionPromise;
}

function handleFollowerRpcResponse(message: UnknownRecord): void {
  const rpcId = typeof message.rpcId === 'number' ? message.rpcId : null;
  const payload = isRecord(message.message) ? message.message : null;
  if (rpcId === null || !payload) return;
  const pending = pendingRemoteRpcs.get(rpcId);
  if (!pending) return;
  self.postMessage(payload);
  if (isFinalWorkerResponse(payload)) {
    clearTimeout(pending.timer);
    pendingRemoteRpcs.delete(rpcId);
  }
}

function sendRemoteRequest(message: UnknownRecord): void {
  const channel = opfsRpcChannel;
  if (!channel) {
    sendFollowerError(message, new Error('BroadcastChannel không khả dụng cho RPC kho OPFS.'));
    return;
  }
  const rpcId = ++nextRemoteRpcId;
  if (message.type !== 'db-stream-cancel') {
    const timer = setTimeout(() => {
      const pending = pendingRemoteRpcs.get(rpcId);
      if (!pending) return;
      pendingRemoteRpcs.delete(rpcId);
      sendFollowerError(
        pending.message,
        Object.assign(new Error('Leader OPFS không phản hồi; trạng thái lệnh có thể chưa được xác nhận.'), {
          code: 'OPFS_RPC_TIMEOUT',
        }),
      );
      void attemptOpfsPromotion();
    }, OPFS_RPC_TIMEOUT_MS);
    pendingRemoteRpcs.set(rpcId, { message, timer });
  }
  try {
    channel.postMessage(createOpfsRpcRequestEnvelope(OPFS_WORKER_ID, rpcId, message));
  } catch (error) {
    const pending = pendingRemoteRpcs.get(rpcId);
    if (pending) clearTimeout(pending.timer);
    pendingRemoteRpcs.delete(rpcId);
    sendFollowerError(message, error);
  }
}

async function handleRemoteRpcRequest(envelope: UnknownRecord): Promise<void> {
  const clientId = typeof envelope.from === 'string' ? envelope.from : '';
  const rpcId = typeof envelope.rpcId === 'number' ? envelope.rpcId : null;
  const rawMessage = isRecord(envelope.message) ? envelope.message : null;
  if (!clientId || rpcId === null || !rawMessage || opfsRpcRole !== 'leader') return;

  const forwardedMessage = { ...rawMessage };
  const requestId = typeof rawMessage.requestId === 'number' ? rawMessage.requestId : null;
  let route: RemoteRpcRoute | null = null;
  if (requestId !== null) {
    const internalRequestId = nextInternalRequestId--;
    route = {
      clientId,
      rpcId,
      sourceId: requestId,
      sourceType: 'request',
      channel: rawMessage.channel,
    };
    remoteRequestRoutes.set(internalRequestId, route);
    forwardedMessage.requestId = internalRequestId;
  }

  const streamId = typeof rawMessage.streamId === 'number' ? rawMessage.streamId : null;
  if (streamId !== null) {
    const key = createRemoteStreamKey(clientId, streamId);
    let internalStreamId = remoteStreamIds.get(key);
    if (rawMessage.type === 'db-stream-open') {
      internalStreamId = nextInternalRequestId--;
      route = {
        clientId,
        rpcId,
        sourceId: streamId,
        sourceType: 'stream',
        channel: rawMessage.channel,
      };
      remoteStreamIds.set(key, internalStreamId);
      remoteStreamRoutes.set(internalStreamId, route);
    } else if (internalStreamId !== undefined) {
      route = remoteStreamRoutes.get(internalStreamId) ?? null;
      if (route) route.rpcId = rpcId;
    } else if (rawMessage.type !== 'db-stream-cancel') {
      postRpcResponse(
        {
          clientId,
          rpcId,
          sourceId: streamId,
          sourceType: 'stream',
          channel: rawMessage.channel,
        },
        {
          streamId,
          channel: rawMessage.channel,
          error: serializeRpcError(new Error(`Luồng ${streamId} không còn tồn tại trên Leader OPFS.`)),
        },
      );
      return;
    }
    if (internalStreamId !== undefined) forwardedMessage.streamId = internalStreamId;
  }

  if (requestId === null && streamId === null) return;
  await dispatchKnowledgeWorkerMessage(forwardedMessage);
  if (rawMessage.type === 'db-stream-cancel' && streamId !== null) {
    const key = createRemoteStreamKey(clientId, streamId);
    const internalStreamId = remoteStreamIds.get(key);
    if (internalStreamId !== undefined) {
      remoteStreamIds.delete(key);
      remoteStreamRoutes.delete(internalStreamId);
    }
  }
}

function ensureOpfsRpcChannel(): BroadcastChannel | null {
  if (opfsRpcChannel) return opfsRpcChannel;
  if (typeof BroadcastChannel === 'undefined') return null;
  try {
    const channel = new BroadcastChannel(OPFS_RPC_CHANNEL_NAME);
    channel.onmessage = (event: MessageEvent<unknown>) => {
      if (!isRecord(event.data) || typeof event.data.kind !== 'string') return;
      const message = event.data;
      if (message.kind === 'rpc-request') {
        void ensureOpfsRpcRole()
          .then((role) => role === 'leader' ? handleRemoteRpcRequest(message) : undefined)
          .catch((error: unknown) => {
            console.error('Demi: RPC từ Follower không xử lý được.', error);
          });
      } else if (message.kind === 'rpc-response' && message.to === OPFS_WORKER_ID) {
        handleFollowerRpcResponse(message);
      }
    };
    (channel as BroadcastChannel & { unref?: () => void }).unref?.();
    opfsRpcChannel = channel;
    return channel;
  } catch (error) {
    console.info('Demi: không thể mở BroadcastChannel RPC OPFS.', error);
    return null;
  }
}

async function initializeOpfsRpcRole(): Promise<WorkerRpcRole> {
  const channel = ensureOpfsRpcChannel();
  await knowledgeStoreModule.initSqliteKnowledgeDb();
  await ensureWasmRuntimeReady();
  const mode = knowledgeStoreModule.getSqliteKnowledgeStorageMode();
  if (mode === 'follower') {
    if (!channel) {
      throw new Error('OPFS đang được tab khác sử dụng nhưng BroadcastChannel không khả dụng.');
    }
    opfsRpcRole = 'follower';
    opfsPromotionTimer = setInterval(() => {
      void attemptOpfsPromotion().catch((error: unknown) => {
        console.info('Demi: thử lên Leader OPFS thất bại.', error);
      });
    }, OPFS_PROMOTION_INTERVAL_MS);
  } else if (mode === 'opfs' && channel) {
    becomeOpfsLeader();
  } else {
    opfsRpcRole = 'standalone';
  }
  return opfsRpcRole;
}

function ensureOpfsRpcRole(): Promise<WorkerRpcRole> {
  opfsRpcRolePromise ??= initializeOpfsRpcRole().catch((error) => {
    opfsRpcRolePromise = null;
    throw error;
  });
  return opfsRpcRolePromise;
}

function shutdownOpfsRpc(): void {
  clearOpfsPromotionTimer();
  for (const pending of pendingRemoteRpcs.values()) clearTimeout(pending.timer);
  pendingRemoteRpcs.clear();
  opfsRpcChannel?.close();
  opfsRpcChannel = null;
}

const SUPPORTED_WORKER_TYPES = new Set([
  'search',
  'install-pack',
  'install-embedding-model',
  'remove-embedding-model',
  'prepare-export-report',
  'resolve-export-report',
  'sync-flat-index',
  'flat-index-stats',
  'compact-flat-index',
]);

function isUnknownRecordArray(value: unknown): value is UnknownRecord[] {
  return Array.isArray(value) && value.every(isRecord);
}

function isKnowledgeExportReport(value: unknown): value is KnowledgeExportReport {
  if (!isRecord(value) || !isRecord(value.data) || !isUnknownRecordArray(value.data.qaData) ||
    !isUnknownRecordArray(value.conflicts) || !isUnknownRecordArray(value.duplicates) ||
    !isUnknownRecordArray(value.resolutions) || !isRecord(value.stats)) {
    return false;
  }
  const stats = value.stats;
  return value.data.qaData.every((record) =>
    typeof record.id === 'string' &&
    typeof record.answer === 'string' &&
    Array.isArray(record.keywords) &&
    record.keywords.every((keyword) => typeof keyword === 'string'),
  ) && value.resolutions.every((resolution) =>
    typeof resolution.action === 'string' &&
    typeof resolution.recordId === 'string' &&
    typeof resolution.question === 'string',
  ) && [
    'original',
    'learned',
    'added',
    'duplicates',
    'conflicts',
    'skipped',
    'total',
  ].every((key) => typeof stats[key] === 'number' && Number.isFinite(stats[key]));
}

async function dispatchKnowledgeWorkerMessage(incoming: UnknownRecord): Promise<void> {
    await ensureWasmRuntimeReady();
    const requestId = incoming.requestId;
    const channel = incoming.channel;
    const type = incoming.type;
    const query = incoming.query;
    const manifest = incoming.manifest;
    const buffer = incoming.buffer;
    const includeCandidates = incoming.includeCandidates;
    const baseData = incoming.baseData;
    const entries = incoming.entries;
    const choices = incoming.choices;
    const precomputedReport = incoming.precomputedReport;
    const force = incoming.force;
    if (typeof type === 'string' && type.startsWith('db-')) {
      await handleDbRequest(incoming);
      return;
    }
    if (typeof requestId !== 'number' || !Number.isSafeInteger(requestId) || requestId < 1) return;
    if (typeof type !== 'string') return;
    if (!SUPPORTED_WORKER_TYPES.has(type)) {
      postWorkerMessage({ requestId, channel, error: 'Loại yêu cầu worker không hợp lệ.' });
      return;
    }

    try {
      if (type === 'sync-flat-index') {
        const db = await requireSqliteKnowledgeDb();
        const { generationId } = sqliteEnsureActiveGeneration(db);
        const start = performance.now();
        ensureWorkerFlatIndexSynced(db, generationId, force === true);
        const buildMs = Number((performance.now() - start).toFixed(2));
        postWorkerMessage({
          requestId,
          channel,
          result: {
            ...workerFlatIndex.getMemoryStats(),
            wasmLinearMemoryBytes: getDemiWasmMemory()?.buffer.byteLength ?? 0,
            buildMs,
          },
        });
        return;
      }

      if (type === 'compact-flat-index') {
        const start = performance.now();
        workerFlatIndex.compact();
        postWorkerMessage({
          requestId,
          channel,
          result: {
            ...workerFlatIndex.getMemoryStats(),
            wasmLinearMemoryBytes: getDemiWasmMemory()?.buffer.byteLength ?? 0,
            compactMs: Number((performance.now() - start).toFixed(2)),
          },
        });
        return;
      }

      if (type === 'flat-index-stats') {
        postWorkerMessage({
          requestId,
          channel,
          result: {
            ...workerFlatIndex.getMemoryStats(),
            wasmLinearMemoryBytes: getDemiWasmMemory()?.buffer.byteLength ?? 0,
          },
        });
        return;
      }

      if (type === 'prepare-export-report') {
        if (!isUnknownRecordArray(entries)) {
          throw new TypeError('Danh sách dữ liệu xuất kiến thức không hợp lệ.');
        }
        const result = await prepareVerifiedExportReport(baseData, entries, {
          chunkSize: 25,
          yieldBetweenChunks: false,
          onProgress: (progress: { stage: string; processed: number; total: number }) => postWorkerMessage({ requestId, channel, progress }),
        });
        postWorkerMessage({ requestId, channel, result });
        return;
      }

      if (type === 'resolve-export-report') {
        if (!isUnknownRecordArray(entries)) {
          throw new TypeError('Danh sách dữ liệu xuất kiến thức không hợp lệ.');
        }
        const result = await resolveVerifiedExportReport(
          baseData,
          entries,
          choices,
          isKnowledgeExportReport(precomputedReport) ? precomputedReport : null,
          (progress: ExportProgressInfo) => postWorkerMessage({ requestId, channel, progress }),
        );
        postWorkerMessage({ requestId, channel, result });
        return;
      }

      if (type === 'remove-embedding-model') {
        const index = await clearPretrainedEmbeddingIndex({
          onProgress: (progress: KnowledgeProgress) => postWorkerMessage({
            requestId,
            channel,
            progress: { stage: 'remove-index', ...progress },
          }),
        });
        const cache = await removePretrainedEmbeddingModel();
        workerFlatIndex.clear();
        postWorkerMessage({ requestId, channel, result: { index, cache } });
        return;
      }

      if (type === 'install-embedding-model') {
        const model = await installPretrainedEmbeddingModel((progress: unknown) => {
          postWorkerMessage({ requestId, channel, progress: { stage: 'download', ...(progress as Record<string, unknown>) } });
        });
        // Do not advertise an old or partially rebuilt index as ready.
        await setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });
        const index = await rebuildPretrainedEmbeddingIndex({
          batchSize: 16,
          onProgress: (progress: KnowledgeProgress) => postWorkerMessage({
            requestId,
            channel,
            progress: { stage: 'index', ...progress },
          }),
        });
        if (index.skipped > 0) {
          throw new Error(
            `Embedding index changed while rebuilding (${index.skipped} records skipped). Retry model indexing.`
          );
        }
        await setKnowledgeMetadata('pretrained-embedding-v1', {
          ready: true,
          model: model.model,
          dtype: model.dtype,
          dimensions: model.dimensions,
          indexed: index.processed,
          installedAt: new Date().toISOString(),
        });
        workerFlatIndex.clear();
        postWorkerMessage({ requestId, channel, result: { model, index } });
        return;
      }

      if (type === 'install-pack') {
        if (!(buffer instanceof ArrayBuffer || ArrayBuffer.isView(buffer)) || buffer.byteLength <= 0) {
          throw new TypeError('Dữ liệu gói kiến thức không hợp lệ hoặc rỗng.');
        }
        const file = new Blob([buffer as BlobPart]);
        const result = await installKnowledgePack({ manifest, file });
        workerFlatIndex.clear();
        postWorkerMessage({ requestId, channel, result });
        return;
      }

      if (typeof query !== 'string' || !query.trim()) {
        postWorkerMessage({ requestId, channel, error: 'Câu hỏi tìm kiếm không hợp lệ.' });
        return;
      }
      const { candidates, vectorResults } = await searchHybridDetailedAccelerated(query);
      const lexicalResult = findBestAnswer(query, candidates);
      const topHybrid = vectorResults[0] ?? null;

      let result: Record<string, unknown>;
      if (lexicalResult.status === 'matched' && lexicalResult.score === 1 && lexicalResult.entry) {
        const matchedHybrid = vectorResults.find(
          (item) => item.record.id === lexicalResult.entry?.id && item.record.source === lexicalResult.entry?.source,
        );
        result = {
          ...lexicalResult,
          questionCoverage: 1,
          ...(matchedHybrid
            ? {
                vectorScore: matchedHybrid.vectorScore,
                lexicalScore: matchedHybrid.lexicalScore,
                bm25Raw: matchedHybrid.bm25Raw,
                matchedIdentifiers: matchedHybrid.matchedIdentifiers,
              }
            : {}),
        };
      } else if (topHybrid && !(lexicalResult.entry && lexicalResult.score >= 0.55 && lexicalResult.score > (Number.isFinite(topHybrid.score) ? topHybrid.score : 0))) {
        const hybridScore = Number.isFinite(topHybrid.score) ? topHybrid.score : 0;
        const hybridStatus = hybridScore >= 0.85
          ? 'matched'
          : (hybridScore >= 0.55 ? 'ambiguous' : 'unknown');
        result = {
          status: hybridStatus,
          answer: topHybrid.record.answer || lexicalResult.answer,
          entry: topHybrid.record,
          score: hybridScore,
          vectorScore: topHybrid.vectorScore,
          lexicalScore: topHybrid.lexicalScore,
          bm25Raw: topHybrid.bm25Raw,
          questionCoverage: topHybrid.questionCoverage,
          ...(topHybrid.matchedIdentifiers ? { matchedIdentifiers: topHybrid.matchedIdentifiers } : {}),
          question: query,
        };
      } else {
        const fallbackCoverage = lexicalResult.entry
          ? computeQueryCoverage(
              query,
              String(lexicalResult.entry.question || ''),
              String(lexicalResult.entry.answer || ''),
              lexicalResult.entry.keywords,
            )
          : 0;
        result = {
          ...lexicalResult,
          questionCoverage: fallbackCoverage,
        };
      }

      const topMetaByKey = new Map<string, HybridKnowledgeSearchResult>();
      for (let i = 0; i < vectorResults.length; i += 1) {
        const item = vectorResults[i];
        topMetaByKey.set(
          makeRecordLookupKey(String(item.record.source || 'learned'), String(item.record.id || '')),
          item,
        );
      }

      const context = includeCandidates
        ? candidates.slice(0, 3).map((item) => {
            const matchedMeta = topMetaByKey.get(
              makeRecordLookupKey(String(item.source || 'learned'), String(item.id || '')),
            );
            return {
              id: item.id,
              question: item.question || '',
              keywords: Array.isArray(item.keywords) ? item.keywords.slice(0, 12) : [],
              answer: typeof item.answer === 'string' ? sliceTextHeadSafe(item.answer, 2400) : '',
              source: item.source || '',
              category: item.category || item.categoryId || '',
              categoryId: item.categoryId || item.category || '',
              ...(matchedMeta
                ? {
                    score: matchedMeta.score,
                    ...(typeof matchedMeta.vectorScore === 'number' ? { vectorScore: matchedMeta.vectorScore } : {}),
                    ...(typeof matchedMeta.lexicalScore === 'number' ? { lexicalScore: matchedMeta.lexicalScore } : {}),
                    ...(typeof matchedMeta.bm25Raw === 'number' ? { bm25Raw: matchedMeta.bm25Raw } : {}),
                  }
                : {}),
            };
          })
        : undefined;
      postWorkerMessage({
        requestId,
        channel,
        result,
        candidateCount: candidates.length,
        ...(context ? { candidates: context } : {}),
      });
    } catch (error) {
      postWorkerMessage({
        requestId,
        channel,
        error: formatErrorMessage(error, 'Không thể tìm kiếm kho kiến thức.'),
      });
    }
}

if (isDedicatedWorkerEnv) {
  self.addEventListener('beforeunload', () => {
    shutdownOpfsRpc();
    void closeSqliteKnowledgeDb().catch((error: unknown) => {
      console.info('Demi: không thể đóng SQLite trước khi worker thoát.', error);
    });
  });
  self.addEventListener('message', async (event) => {
    const incoming = isRecord(event.data) ? event.data : {};
    if (incoming.type === 'terminate') {
      shutdownOpfsRpc();
      try {
        for (const reader of rpcStreamReaders.values()) {
          await reader.cancel();
        }
        rpcStreamReaders.clear();
        workerFlatIndex.clear();
        await closeSqliteKnowledgeDb();
      } catch (error) {
        console.info('Demi: lỗi khi đóng kho SQLite của worker.', error);
      } finally {
        self.close();
      }
      return;
    }

    try {
      const role = await ensureOpfsRpcRole();
      if (role === 'follower') {
        sendRemoteRequest(incoming);
      } else {
        await dispatchKnowledgeWorkerMessage(incoming);
      }
    } catch (error) {
      sendFollowerError(incoming, error);
    }
  });
}
