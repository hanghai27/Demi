import {
  assertValidKnowledgeSource,
  buildRecordEmbeddingInput,
  formatErrorMessage,
  mergeHybridRankedCandidates,
  sliceTextHeadSafe,
  type UnknownRecord,
} from './../../utils/textNormalization.ts';
import { installWasmEngines, loadDemiWasm } from '../../bindings/demiWasm.ts';
import { findBestAnswer } from './../../engines/retrieval/chatbotEngine.ts';
import {
  OFFLINE_EMBEDDING_DIMENSIONS,
  embedTextOffline,
  embedTextOfflineInto,
  installPretrainedEmbeddingModel,
  removePretrainedEmbeddingModel,
} from './../../engines/retrieval/embeddingEngine.ts';
import {
  installKnowledgePack,
  prepareVerifiedExportReport,
  resolveVerifiedExportReport,
  type ExportProgressInfo,
} from './../../features/knowledge/knowledgePack.ts';
import {
  clearPretrainedEmbeddingIndex,
  rebuildPretrainedEmbeddingIndex,
  setKnowledgeMetadata,
  type KnowledgeProgress,
} from './../database/knowledgeDatabase.ts';
import * as knowledgeDatabaseModule from './../database/knowledgeDatabase.ts';
import * as knowledgeBackupModule from './../backup/knowledgeBackup.ts';
import * as generationIndexingModule from './../database/generationIndexing.ts';
import {
  deserializeRpcArgs,
  requireSqliteKnowledgeDb,
  sqliteEnsureActiveGeneration,
  sqliteGetPretrainedEmbeddingMetadata,
  sqliteSearchCandidates,
  sqliteSearchPretrainedKnowledgeVectors,
  sqliteSearchPretrainedVectors,
  type GenerationKnowledgeRecord,
  type KnowledgeSearchResult,
  type SqliteDatabase,
} from './../database/generationIndexing.ts';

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
export const DEMF_META_STRIDE_U32 = 11;

const SOURCE_CODE_MASK = 0b11;
const FLAG_ACTIVE = 1 << 2;
const FLAG_APPROVED = 1 << 3;

const DEFAULT_INITIAL_SLOTS = 64;
const DEFAULT_INITIAL_BLOB_BYTES = 4096;
const COMPACT_DEAD_BYTE_MIN = 65_536;
const COMPACT_DEAD_SLOT_MIN = 1024;
const MAX_UTF8_BLOB_BYTES = 0xffff_ffff;
const KEYWORD_SEPARATOR = '\u001f';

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
  private readonly slotLookup = new Map<string, number>();
  private readonly freeSlots: number[] = [];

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

  get metaTable(): Uint32Array {
    return this._metaTable;
  }

  get utf8Blob(): Uint8Array {
    return this._utf8Blob;
  }

  get vectorMatrix(): Float32Array {
    return this._vectorMatrix;
  }

  get generationId(): string | null {
    return this._generationId;
  }

  get count(): number {
    return this._activeCount;
  }

  get slotCount(): number {
    return this._slotCount;
  }

  get slotCapacity(): number {
    return this._slotCapacity;
  }

  get utf8UsedBytes(): number {
    return this._blobUsedBytes;
  }

  clear(generationId: string | null = null): void {
    this._generationId = generationId;
    this._slotCount = 0;
    this._activeCount = 0;
    this._blobUsedBytes = 0;
    this._deadUtf8Bytes = 0;
    this.slotLookup.clear();
    this.freeSlots.length = 0;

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
    return this.slotLookup.has(makeRecordLookupKey(source, id));
  }

  getMemoryStats(): FlatKnowledgeIndexStats {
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
    return cursor;
  }

  /**
   * Compacts both dead UTF-8 arena gaps and tombstoned slots/vectors in RAM,
   * reclaiming excess capacity down to the next power-of-2 size.
   */
  compact(): void {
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
      nextSlot += 1;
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
  }

  upsertRecord(record: FlatKnowledgeRecordInput): number {
    if (!record || typeof record.id !== 'string' || !record.id) {
      throw new TypeError('Bản ghi DEMF v2 phải có id hợp lệ.');
    }
    const source = typeof record.source === 'string' && record.source ? record.source : 'learned';
    assertValidKnowledgeSource(source);

    const key = makeRecordLookupKey(source, record.id);
    const existingSlot = this.slotLookup.get(key);
    let slot: number;

    if (existingSlot !== undefined) {
      slot = existingSlot;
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
    const approved = !record.status || record.status === 'approved';
    const embeddingInput = buildRecordEmbeddingInput(
      question,
      answer,
      record.aliases,
      record.keywords,
    );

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
    );
    this.compactUtf8BlobIfNeeded();
    return slot;
  }

  deleteRecord(source: string, id: string): boolean {
    if (!source || !id) return false;
    const key = makeRecordLookupKey(source, id);
    const slot = this.slotLookup.get(key);
    if (slot === undefined) return false;

    const metaBase = slot * DEMF_META_STRIDE_U32;
    this.addDeadBytesForSlot(metaBase);
    this._metaTable[metaBase + META_FLAGS] = 0;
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
            approved = !parsed.status || parsed.status === 'approved';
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
        );
      }
    } finally {
      stmt.finalize();
    }

    return this._activeCount;
  }

  decodeSlot(slot: number): FlatIndexDecodedRecord | null {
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
    if (this._activeCount === 0) return [];

    let queryVec: Float32Array;
    if (typeof queryOrVector === 'string') {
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

    let maxAbs = 0;
    for (let d = 0; d < this.dimensions; d += 1) {
      const v = queryVec[d];
      if (!Number.isFinite(v)) throw new TypeError('Vector truy vấn chứa giá trị không hữu hạn.');
      const abs = Math.abs(v);
      if (abs > maxAbs) maxAbs = abs;
    }
    if (maxAbs === 0) return [];

    let scaledSumSq = 0;
    for (let d = 0; d < this.dimensions; d += 1) {
      const scaled = queryVec[d] / maxAbs;
      scaledSumSq += scaled * scaled;
    }
    const norm = maxAbs * Math.sqrt(scaledSumSq);
    if (!Number.isFinite(norm) || norm === 0) return [];

    let unitQuery = queryVec;
    if (Math.abs(norm - 1) >= 1e-5) {
      unitQuery = new Float32Array(this.dimensions);
      const invNorm = 1 / norm;
      for (let d = 0; d < this.dimensions; d += 1) {
        unitQuery[d] = queryVec[d] * invNorm;
      }
    }

    const sourceFilterCode = source === null ? -1 : SOURCE_TO_CODE[source];
    const heapSlots = new Int32Array(limit);
    const heapScores = new Float64Array(limit);
    let heapSize = 0;

    const meta = this._metaTable;
    const matrix = this._vectorMatrix;
    const dims = this.dimensions;
    const slots = this._slotCount;

    for (let slot = 0; slot < slots; slot += 1) {
      const flags = meta[slot * DEMF_META_STRIDE_U32 + META_FLAGS];
      if ((flags & FLAG_ACTIVE) === 0) continue;
      if (approvedOnly && (flags & FLAG_APPROVED) === 0) continue;
      if (sourceFilterCode >= 0 && (flags & SOURCE_CODE_MASK) !== sourceFilterCode) continue;

      const vecOffset = slot * dims;
      let dot = 0;
      if (dims === 128) {
        for (let d = 0; d < 128; d += 8) {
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

      if (!Number.isFinite(dot)) continue;
      const score = dot > 1 ? 1 : (dot < -1 ? -1 : dot);
      if (score < minScore) continue;

      if (heapSize < limit) {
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

    if (heapSize === 0) return [];

    // Decode UTF-8 fields strictly for the Top-K winners only.
    const matches: FlatIndexSearchMatch[] = [];
    for (let i = 0; i < heapSize; i += 1) {
      const slot = heapSlots[i];
      const decoded = this.decodeSlot(slot);
      if (!decoded) continue;
      matches.push({
        slot,
        score: heapScores[i],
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
): KnowledgeSearchResult[] {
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
): Promise<KnowledgeSearchResult[]> {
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
  const pretrained = await sqliteSearchPretrainedKnowledgeVectors(db, generationId, query, {
    source,
    limit,
    candidateLimit,
    minScore,
  });
  if (pretrained?.length) return pretrained;
  return searchVectorsWithFlatIndex(db, generationId, query, {
    source,
    limit,
    minScore,
  });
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

  let vectorResults: KnowledgeSearchResult[] | null = null;
  if (pretrainedQueryVector instanceof Float32Array) {
    vectorResults = sqliteSearchPretrainedVectors(db, generationId, pretrainedQueryVector, {
      source,
      limit: vectorLimit,
      candidateLimit,
      minScore,
    });
  } else if (sqliteGetPretrainedEmbeddingMetadata(db)?.ready) {
    vectorResults = await sqliteSearchPretrainedKnowledgeVectors(db, generationId, query, {
      source,
      limit: vectorLimit,
      candidateLimit,
      minScore,
    });
  }

  if (!vectorResults?.length) {
    vectorResults = searchVectorsWithFlatIndex(db, generationId, query, {
      source,
      limit: vectorLimit,
      minScore,
    });
  }

  return mergeHybridRankedCandidates(vectorResults, lexical, maxCandidates);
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

  const activeGenId = generationIndexingModule.sqliteActiveGenerationId(db);
  if (!activeGenId || workerFlatIndex.generationId !== activeGenId) {
    return;
  }

  if (
    fn === 'putKnowledgeRecord' ||
    fn === 'saveLearnedKnowledgeRecord' ||
    fn === 'sqlitePutKnowledgeRecord'
  ) {
    if (result && typeof result === 'object' && typeof (result as UnknownRecord).id === 'string') {
      workerFlatIndex.upsertRecord(result as unknown as FlatKnowledgeRecordInput);
    }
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

const wasmRuntimeReady = isDedicatedWorkerEnv
  ? loadDemiWasm().then((wasm) => {
      installWasmEngines(wasm);
    }).catch((error) => {
      // Never leave RPC callers hanging: WASM-dependent calls fail per-request
      // with their own errors, while pure-SQL db-invoke paths stay usable.
      console.error('Demi WASM không khởi tạo được trong worker tìm kiếm.', error);
    })
  : Promise.resolve();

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
  knowledgeDatabase: knowledgeDatabaseModule as unknown as Record<string, unknown>,
  knowledgeBackup: knowledgeBackupModule as unknown as Record<string, unknown>,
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
    self.postMessage(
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
    const target = (generationIndexingModule as unknown as Record<string, unknown>)[fn];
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
    self.postMessage({ requestId, channel: message.channel, result });
  } catch (error) {
    self.postMessage({ requestId, channel: message.channel, error: serializeRpcError(error) });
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
    self.postMessage({ streamId, channel: message.channel, ready: true });
  } catch (error) {
    self.postMessage({ streamId, channel: message.channel, error: serializeRpcError(error) });
  }
}

async function handleDbStreamNext(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const reader = rpcStreamReaders.get(streamId);
  if (!reader) {
    self.postMessage({ streamId, channel: message.channel, error: { name: 'Error', message: `Luồng ${streamId} không tồn tại.` } });
    return;
  }
  try {
    const { done, value } = await reader.read();
    if (done) {
      rpcStreamReaders.delete(streamId);
      self.postMessage({ streamId, channel: message.channel, done: true });
    } else {
      self.postMessage({ streamId, channel: message.channel, chunk: value });
    }
  } catch (error) {
    rpcStreamReaders.delete(streamId);
    self.postMessage({ streamId, channel: message.channel, error: serializeRpcError(error) });
  }
}

function handleDbStreamCancel(message: UnknownRecord) {
  const streamId = message.streamId as number;
  const reader = rpcStreamReaders.get(streamId);
  rpcStreamReaders.delete(streamId);
  if (reader) {
    void reader.cancel().catch(() => {});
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

const SUPPORTED_WORKER_TYPES = new Set([
  'search',
  'install-pack',
  'install-embedding-model',
  'remove-embedding-model',
  'prepare-export-report',
  'resolve-export-report',
  'sync-flat-index',
  'flat-index-stats',
]);

if (isDedicatedWorkerEnv) {
  self.addEventListener('message', async (event) => {
    await wasmRuntimeReady;
    const {
      requestId,
      channel,
      type,
      query,
      manifest,
      buffer,
      includeCandidates,
      baseData,
      entries,
      choices,
      precomputedReport,
      force,
    } = event.data || {};
    if (typeof type === 'string' && type.startsWith('db-')) {
      await handleDbRequest(event.data || {});
      return;
    }
    if (!Number.isSafeInteger(requestId) || requestId < 1) return;
    if (!SUPPORTED_WORKER_TYPES.has(type)) {
      self.postMessage({ requestId, channel, error: 'Loại yêu cầu worker không hợp lệ.' });
      return;
    }

    try {
      if (type === 'sync-flat-index') {
        const db = await requireSqliteKnowledgeDb();
        const { generationId } = sqliteEnsureActiveGeneration(db);
        const start = performance.now();
        ensureWorkerFlatIndexSynced(db, generationId, force === true);
        const buildMs = Number((performance.now() - start).toFixed(2));
        self.postMessage({
          requestId,
          channel,
          result: {
            ...workerFlatIndex.getMemoryStats(),
            buildMs,
          },
        });
        return;
      }

      if (type === 'flat-index-stats') {
        self.postMessage({
          requestId,
          channel,
          result: workerFlatIndex.getMemoryStats(),
        });
        return;
      }

      if (type === 'prepare-export-report') {
        const result = await prepareVerifiedExportReport(baseData, entries, {
          chunkSize: 25,
          yieldBetweenChunks: false,
          onProgress: (progress: { stage: string; processed: number; total: number }) => self.postMessage({ requestId, channel, progress }),
        });
        self.postMessage({ requestId, channel, result });
        return;
      }

      if (type === 'resolve-export-report') {
        const result = await resolveVerifiedExportReport(
          baseData,
          entries,
          choices,
          precomputedReport,
          (progress: ExportProgressInfo) => self.postMessage({ requestId, channel, progress }),
        );
        self.postMessage({ requestId, channel, result });
        return;
      }

      if (type === 'remove-embedding-model') {
        const index = await clearPretrainedEmbeddingIndex({
          onProgress: (progress: KnowledgeProgress) => self.postMessage({
            requestId,
            channel,
            progress: { stage: 'remove-index', ...progress },
          }),
        });
        const cache = await removePretrainedEmbeddingModel();
        workerFlatIndex.clear();
        self.postMessage({ requestId, channel, result: { index, cache } });
        return;
      }

      if (type === 'install-embedding-model') {
        const model = await installPretrainedEmbeddingModel((progress: unknown) => {
          self.postMessage({ requestId, channel, progress: { stage: 'download', ...(progress as Record<string, unknown>) } });
        });
        // Do not advertise an old or partially rebuilt index as ready.
        await setKnowledgeMetadata('pretrained-embedding-v1', { ready: false, indexed: 0 });
        const index = await rebuildPretrainedEmbeddingIndex({
          batchSize: 16,
          onProgress: (progress: KnowledgeProgress) => self.postMessage({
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
        self.postMessage({ requestId, channel, result: { model, index } });
        return;
      }

      if (type === 'install-pack') {
        if (!(buffer instanceof ArrayBuffer || ArrayBuffer.isView(buffer)) || buffer.byteLength <= 0) {
          throw new TypeError('Dữ liệu gói kiến thức không hợp lệ hoặc rỗng.');
        }
        const file = new Blob([buffer as BlobPart]);
        const result = await installKnowledgePack({ manifest, file });
        workerFlatIndex.clear();
        self.postMessage({ requestId, channel, result });
        return;
      }

      if (typeof query !== 'string' || !query.trim()) {
        self.postMessage({ requestId, channel, error: 'Câu hỏi tìm kiếm không hợp lệ.' });
        return;
      }
      const candidates = await searchHybridCandidatesAccelerated(query);
      const result = findBestAnswer(query, candidates);
      const context = includeCandidates
        ? candidates.slice(0, 3).map((item) => ({
            id: item.id,
            question: item.question || '',
            keywords: Array.isArray(item.keywords) ? item.keywords.slice(0, 12) : [],
            answer: typeof item.answer === 'string' ? sliceTextHeadSafe(item.answer, 2400) : '',
            source: item.source || '',
            category: item.category || item.categoryId || '',
            categoryId: item.categoryId || item.category || '',
          }))
        : undefined;
      self.postMessage({
        requestId,
        channel,
        result,
        candidateCount: candidates.length,
        ...(context ? { candidates: context } : {}),
      });
    } catch (error) {
      self.postMessage({
        requestId,
        channel,
        error: formatErrorMessage(error, 'Không thể tìm kiếm kho kiến thức.'),
      });
    }
  });
}
