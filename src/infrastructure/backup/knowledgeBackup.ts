import {
  getGenerationCutoverConfig,
  getKnowledgePage,
  getKnowledgeReviewPage,
  getKnowledgeVersionPage,
  normalizeKnowledgeRecord,
  rollbackActiveGeneration,
} from './../database/knowledgeDatabase.ts';
import {
  GENERATION_CLEANUP_PREFIX,
  checkStorageQuotaForBytes,
  createUniqueId,
  initSqliteKnowledgeDb,
  isRemoteKnowledgeStore,
  remoteKnowledgeInvoke,
  remoteKnowledgeOpenStream,
  sha256Hex,
  sqliteActivateGeneration,
  sqliteAssertWriteBarrierClear,
  sqliteCleanupOldGenerations,
  sqliteCountStagedRestore,
  sqliteCreateBuildingGeneration,
  sqliteDeleteGenerationById,
  sqliteDeleteMetadataValue,
  sqliteDeleteStagedRestoreRows,
  sqliteGetMetadataValue,
  sqliteGetPage,
  sqliteGetReviewPage,
  sqliteGetVersionPage,
  sqliteListGenerations,
  sqliteListMetadataEntries,
  sqliteMarkGenerationReady,
  sqlitePutRecordsToGeneration,
  sqlitePutReviewProposalsToGeneration,
  sqlitePutVersionsToGeneration,
  sqliteReadActivePointer,
  sqliteReadCutoverConfig,
  sqliteReadStagedRestorePage,
  sqliteSetMetadataValue,
  sqliteStageRestoreBatch,
} from './../database/generationIndexing.ts';
import type {
  GenerationReviewProposal,
  GenerationVersionRecord,
  SqliteDatabase,
} from './../database/generationIndexing.ts';
import {
  collectPaginatedRecords,
  createKnowledgeSignature,
  KNOWLEDGE_SOURCES,
  formatErrorMessage,
  formatLocaleCount,
  isValidReviewProposal,
  isValidVersionRecord,
} from './../../utils/textNormalization.ts';
import { MAX_KNOWLEDGE_PACK_BYTES } from './../../features/knowledge/knowledgePack.ts';
import {
  CHAT_STORAGE_KEY,
  CUSTOM_KNOWLEDGE_BASE_KEY,
  CUSTOM_KNOWLEDGE_KEY,
  captureLocalBackupSnapshot,
  createFullBackup,
  downloadJsonFileAsync,
  LEARNED_KEY,
  loadChatHistory,
  parseFullBackup,
  restoreFullBackup,
  restoreLocalBackupSnapshot,
  UNKNOWN_QUESTIONS_KEY,
  type StorageLike,
} from './../../utils/chatStorage.ts';

const KNOWLEDGE_BACKUP_FORMAT = 'demi-knowledge-stream';
const KNOWLEDGE_BACKUP_VERSION = 2;
const KNOWLEDGE_BACKUP_CHUNK_SIZE = 1000;
const BACKUP_CRYPTO_ERROR = 'Trình duyệt cần Web Crypto API để kiểm tra checksum backup.';

type BackupProgressInfo = {
  stage?: string;
  processed?: number;
  total?: number;
  chunks?: number;
  records?: number;
  label?: string;
};
type BackupProgressCallback = (progress: BackupProgressInfo) => void;

type KnowledgeBackupSource = (typeof KNOWLEDGE_SOURCES)[number];

interface StreamBackupHeader {
  type: 'header';
  format: string;
  version: number;
  createdAt?: string;
  chunkSize?: number;
  sources: string[];
  includesHistory?: boolean;
}

interface StreamBackupEnd {
  type: 'end';
  chunks: number;
  records: number;
  rootChecksum: string;
}

interface StreamBackupComplete {
  type: 'complete';
  version: number;
  chunks: number;
  records: number;
  rootChecksum: string;
}

interface SnapshotPageInfo {
  records?: unknown[];
  hasMore?: boolean;
  nextCursor?: unknown;
  generationId?: string;
  pointerRevision?: number | null;
}

interface StagedBackupEntry {
  source: string;
  id: string;
  [key: string]: unknown;
}

interface ReadableBackupFile {
  name?: string;
  size?: number;
  stream?: () => ReadableStream<Uint8Array>;
  text?: () => Promise<unknown>;
}

type VerifiedStreamEntry =
  | { type: 'version'; rawRecord: StagedBackupEntry; version: GenerationVersionRecord }
  | { type: 'review'; rawRecord: StagedBackupEntry; proposal: GenerationReviewProposal }
  | { type: 'record'; source: KnowledgeBackupSource; record: StagedBackupEntry }
  | StreamBackupComplete;

type RestoreSources = readonly string[];

interface RestoreStreamOptions {
  batchSize?: number;
  replaceSources?: RestoreSources;
  retainCount?: number;
  reason?: string;
}

interface CommitStagedRestoreOptions {
  replaceSources?: RestoreSources;
  retainCount?: number;
}

interface RestoreJournal {
  restoreId?: string;
  state?: string;
  records?: number;
  startedAt?: string;
  generationId?: string;
  createdAt?: string;
  reason?: string;
  [key: string]: unknown;
}

async function requireSqliteKnowledgeDb(): Promise<SqliteDatabase> {
  const db = await initSqliteKnowledgeDb();
  if (!db) {
    throw new Error('Kho kiến thức SQLite không khả dụng trên trình duyệt này.');
  }
  return db;
}

/**
 * Remote-store dispatch for knowledgeBackup RPCs. Returns a pending promise
 * when the store lives in the dedicated worker, or null when the caller must
 * run the local SQLite path.
 */
function invokeBackup(fn: string, args: unknown[]): Promise<never> | null {
  return isRemoteKnowledgeStore()
    ? remoteKnowledgeInvoke(fn, args, 'knowledgeBackup')
    : null;
}

type StagedRestoreResult = {
  restoreId: string;
  records: number;
  chunks: number;
  rootChecksum?: string;
  state: 'staged';
};

type BundledKnowledgeData = typeof import('../../data/demi-knowledge.json');

type BackupRecord = Record<string, unknown> & { source?: unknown };

interface FullBackupData {
  storage: Record<string, unknown>;
  bundledKnowledge: Record<string, unknown> & { qaData: BackupRecord[] };
  knowledgeHistory: { versions: unknown[]; reviews: unknown[] };
  [key: string]: unknown;
}

interface BackupSummary {
  schemaVersion: unknown;
  original: number;
  learned: number;
  unknown: number;
  chat: number;
  versions: number;
  reviews: number;
}

export type PendingBackup =
  | { kind: 'full-backup'; fileName: string; backup: FullBackupData; summary: BackupSummary; signature?: string }
  | { kind: 'streaming-backup'; fileName: string; staged: StagedRestoreResult };

type FullBackupPending = Extract<PendingBackup, { kind: 'full-backup' }>;
type StreamingBackupPending = Extract<PendingBackup, { kind: 'streaming-backup' }>;

export interface BackupNotice {
  type?: string;
  title?: string;
  message?: string;
  warnings?: string[];
  [key: string]: unknown;
}

export type BackupProgressState = (BackupProgressInfo & { active?: boolean }) | null;

interface BackupManagementOptions {
  knowledgeData: unknown;
  setKnowledgeSnapshot(snapshot: { data: BundledKnowledgeData; signature: string }): void;
  setMessages(messages: unknown): void;
  refreshAfterFullRestore(): unknown;
  refreshLearnedKnowledge(): unknown;
  refreshReviewProposals(): unknown;
  clearExportReview(): unknown;
  appendBotReply(text: string): unknown;
  setBackupProgress?(progress: BackupProgressState): void;
  setBackupNotice?(notice: BackupNotice | null): void;
  setPendingBackupConfirm?(pending: PendingBackup | null): void;
  setShowLearningManager?(open: boolean): void;
}

interface SaveFilePickerType {
  description?: string;
  accept: Record<string, readonly string[]>;
}

interface SaveFilePickerOptions {
  suggestedName?: string;
  types?: SaveFilePickerType[];
}

interface SaveFilePickerHandle {
  createWritable: () => Promise<WritableStream>;
}

interface BackupFileLike {
  name: string;
  size: number;
  stream?: () => ReadableStream<Uint8Array>;
  text: () => Promise<unknown>;
}

interface BackupImportEvent {
  currentTarget: {
    files?: ArrayLike<BackupFileLike> | null;
    value: string;
  };
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function validateStreamBackupHeader(item: Record<string, unknown>): StreamBackupHeader {
  const version = item.version;
  const sources = item.sources;
  if (item.type !== 'header' || item.format !== KNOWLEDGE_BACKUP_FORMAT ||
    typeof version !== 'number' || ![1, KNOWLEDGE_BACKUP_VERSION].includes(version) ||
    !Array.isArray(sources) ||
    KNOWLEDGE_SOURCES.some((source) => !sources.includes(source))) {
    throw new Error('Định dạng hoặc phiên bản backup không được hỗ trợ.');
  }
  if (version === KNOWLEDGE_BACKUP_VERSION && item.includesHistory !== true) {
    throw new Error('Backup streaming thiếu lịch sử phiên bản và rà soát.');
  }
  return item as unknown as StreamBackupHeader;
}

function line(value: unknown) {
  return new TextEncoder().encode(`${JSON.stringify(value)}\n`);
}

async function* backupLines({
  chunkSize = KNOWLEDGE_BACKUP_CHUNK_SIZE,
  onProgress,
}: {
  chunkSize?: number;
  onProgress?: BackupProgressCallback;
} = {}) {
  if (!Number.isInteger(chunkSize) || chunkSize < 1 || chunkSize > 1000) {
    throw new RangeError('chunkSize phải nằm trong khoảng 1–1.000.');
  }

  const initialCutover = await getGenerationCutoverConfig().catch(() => null);
  const initialActiveId = initialCutover?.activeGenerationId;
  let pinnedGenerationId: string | null = typeof initialActiveId === 'string' ? initialActiveId : null;
  let pinnedPointerRevision: number | null = null;
  const assertSameSnapshot = (page: SnapshotPageInfo) => {
    if (pinnedGenerationId === null && page?.generationId) {
      pinnedGenerationId = page.generationId;
    }
    if (pinnedPointerRevision === null && page?.pointerRevision != null) {
      pinnedPointerRevision = page.pointerRevision;
    }
  };
  const pinOptions = () => (pinnedGenerationId
    ? { expectedGenerationId: pinnedGenerationId, expectedPointerRevision: pinnedPointerRevision }
    : {});

  yield line({
    type: 'header',
    format: KNOWLEDGE_BACKUP_FORMAT,
    version: KNOWLEDGE_BACKUP_VERSION,
    createdAt: new Date().toISOString(),
    chunkSize,
    sources: KNOWLEDGE_SOURCES,
    includesHistory: true,
  });

  let chunkIndex = 0;
  let totalRecords = 0;
  let chain = '0'.repeat(64);
  let batch: unknown[] = [];

  const emitChunk = async function* (records: unknown[]) {
    const payload = JSON.stringify(records);
    const checksum = await sha256Hex(payload, BACKUP_CRYPTO_ERROR);
    chain = await sha256Hex(`${chain}:${chunkIndex}:${checksum}`, BACKUP_CRYPTO_ERROR);
    yield line({ type: 'chunk', index: chunkIndex, count: records.length, checksum, chain, records });
    chunkIndex += 1;
    totalRecords += records.length;
    onProgress?.({ stage: 'export', processed: totalRecords, chunks: chunkIndex });
  };

  const iterateExportEntries = async function* () {
    for (const source of KNOWLEDGE_SOURCES) {
      let afterId = null;
      while (true) {
        const page = await getKnowledgePage({ source, afterId, limit: 200, ...pinOptions() });
        assertSameSnapshot(page);
        for (const record of page.records) yield record;
        if (!page.hasMore) break;
        afterId = page.nextCursor;
      }
    }
    let versionCursor: string[] | null = null;
    while (true) {
      const page = await getKnowledgeVersionPage({ afterKey: versionCursor, limit: 1000, ...pinOptions() });
      assertSameSnapshot(page);
      for (const version of page.records) {
        yield {
          backupType: 'knowledge-version',
          source: 'version',
          id: JSON.stringify([version.source, version.recordId, version.versionId]),
          version,
        };
      }
      if (!page.hasMore) break;
      versionCursor = page.nextCursor;
    }

    let reviewCursor: string | null = null;
    while (true) {
      const page = await getKnowledgeReviewPage({ afterId: reviewCursor, limit: 1000, ...pinOptions() });
      assertSameSnapshot(page);
      for (const proposal of page.records) {
        yield {
          backupType: 'knowledge-review',
          source: 'review',
          id: proposal.proposalId,
          proposal,
        };
      }
      if (!page.hasMore) break;
      reviewCursor = page.nextCursor;
    }
  };

  for await (const entry of iterateExportEntries()) {
    batch.push(entry);
    if (batch.length >= chunkSize) {
      yield* emitChunk(batch);
      batch = [];
    }
  }
  if (batch.length) yield* emitChunk(batch);
  yield line({ type: 'end', chunks: chunkIndex, records: totalRecords, rootChecksum: chain });
}

export function createKnowledgeBackupStream(options: {
  chunkSize?: number;
  onProgress?: BackupProgressCallback;
}) {
  if (isRemoteKnowledgeStore()) {
    // ReadableStream cannot cross postMessage; the transport rebuilds a
    // pull-based stream backed by the worker's export generator.
    return remoteKnowledgeOpenStream('createKnowledgeBackupStream', [options], 'knowledgeBackup');
  }
  const iterator = backupLines(options);
  return new ReadableStream({
    async pull(controller) {
      try {
        const next = await iterator.next();
        if (next.done) controller.close();
        else controller.enqueue(next.value);
      } catch (error) {
        controller.error(error);
      }
    },
    async cancel() {
      await iterator.return?.();
    },
  });
}

/** @returns {Promise<never>} */
async function discardAfterRestoreFailure(restoreId: string, originalError: unknown): Promise<never> {
  try {
    await discardStagedKnowledgeRestore(restoreId);
  } catch (cleanupError) {
    const originalMessage = formatErrorMessage(originalError, String(originalError));
    const cleanupMessage = formatErrorMessage(cleanupError, String(cleanupError));
    throw new Error(
      `Khôi phục thất bại (${originalMessage}) và không thể dọn staging (${cleanupMessage}).`,
      { cause: cleanupError }
    );
  }
  throw originalError;
}

async function putStagedBatch(db: SqliteDatabase, restoreId: string, records: StagedBackupEntry[]) {
  sqliteStageRestoreBatch(db, restoreId, records);
}

async function* readLines(file: ReadableBackupFile) {
  if (file?.stream && typeof file.stream === 'function') {
    const reader = file.stream().getReader();
    const decoder = new TextDecoder();
    let pending = '';
    let finished = false;
    try {
      while (true) {
        const { value, done } = await reader.read();
        pending += decoder.decode(value || new Uint8Array(), { stream: !done });
        let newline;
        while ((newline = pending.indexOf('\n')) >= 0) {
          const current = pending.slice(0, newline);
          pending = pending.slice(newline + 1);
          if (current.trim()) yield current;
        }
        if (done) {
          finished = true;
          break;
        }
      }
      if (pending.trim()) yield pending;
    } finally {
      if (!finished) {
        await reader.cancel?.().catch(() => {});
      }
      reader.releaseLock();
    }
    return;
  }
  if (typeof file?.text === 'function') {
    // Compatibility fallback for environments without File.stream().
    const text = await file.text();
    if (typeof text !== 'string') {
      throw new TypeError('Tệp backup không trả về nội dung văn bản.');
    }
    for (const entry of text.split(/\r?\n/)) if (entry.trim()) yield entry;
    return;
  }
  throw new TypeError('Tệp backup không hỗ trợ đọc dạng stream.');
}

async function* iterateVerifiedStreamRecords(
  file: ReadableBackupFile,
  { allowedSources = KNOWLEDGE_SOURCES }: { allowedSources?: readonly string[] } = {},
): AsyncGenerator<VerifiedStreamEntry> {
  if (file?.size != null && file.size <= 0) {
    throw new Error('Tệp backup streaming rỗng hoặc không có dữ liệu.');
  }

  let header: StreamBackupHeader | null = null;
  let end: StreamBackupEnd | null = null;
  let chunkIndex = 0;
  let totalItems = 0;
  let chain = '0'.repeat(64);
  let sawAnyLine = false;

  for await (const rawLine of readLines(file)) {
    sawAnyLine = true;
    let item: Record<string, unknown>;
    try { item = JSON.parse(rawLine) as Record<string, unknown>; }
    catch { throw new Error('Backup chứa dòng JSON không hợp lệ.'); }

    if (!header) {
      header = validateStreamBackupHeader(item);
      continue;
    }

    if (item.type === 'chunk') {
      const chunkIndexValue = item.index;
      const chunkCount = item.count;
      const chunkRecords = item.records;
      if (end || chunkIndexValue !== chunkIndex || !Array.isArray(chunkRecords) ||
        chunkCount !== chunkRecords.length || chunkRecords.length < 1 ||
        chunkRecords.length > 1000) {
        throw new Error('Cấu trúc chunk backup không hợp lệ.');
      }
      const records = chunkRecords as unknown[];
      const payload = JSON.stringify(records);
      const checksum = await sha256Hex(payload, BACKUP_CRYPTO_ERROR);
      if (checksum !== item.checksum) throw new Error(`Checksum chunk ${chunkIndex} không khớp.`);
      chain = await sha256Hex(`${chain}:${chunkIndex}:${checksum}`, BACKUP_CRYPTO_ERROR);
      if (chain !== item.chain) throw new Error(`Chuỗi checksum chunk ${chunkIndex} không khớp.`);

      for (const rawValue of records) {
        totalItems += 1;
        const rawRecord = asRecord(rawValue);
        if (!rawRecord) throw new Error('Backup chứa bản ghi không hợp lệ.');
        if (rawRecord.backupType === 'knowledge-version' && header.version >= 2) {
          const version = rawRecord.version as GenerationVersionRecord;
          if (rawRecord.source !== 'version' || !isValidVersionRecord(version) ||
            rawRecord.id !== JSON.stringify([version.source, version.recordId, version.versionId])) {
            throw new Error('Backup chứa phiên bản kiến thức không hợp lệ.');
          }
          yield { type: 'version', rawRecord: rawRecord as StagedBackupEntry, version };
        } else if (rawRecord.backupType === 'knowledge-review' && header.version >= 2) {
          const proposal = rawRecord.proposal as GenerationReviewProposal;
          if (rawRecord.source !== 'review' || !isValidReviewProposal(proposal) ||
            rawRecord.id !== proposal.proposalId) {
            throw new Error('Backup chứa đề xuất rà soát không hợp lệ.');
          }
          yield { type: 'review', rawRecord: rawRecord as StagedBackupEntry, proposal };
        } else {
          const source = rawRecord.source;
          if (typeof source !== 'string' || !KNOWLEDGE_SOURCES.includes(source as KnowledgeBackupSource)) {
            throw new Error('Backup chứa nguồn kiến thức không hợp lệ.');
          }
          if (!allowedSources.includes(source)) {
            throw new Error(`Backup chứa nguồn "${source}" không nằm trong danh sách thay thế.`);
          }
          yield {
            type: 'record',
            source: source as KnowledgeBackupSource,
            record: normalizeKnowledgeRecord(rawRecord, source) as StagedBackupEntry,
          };
        }
      }
      chunkIndex += 1;
      continue;
    }

    if (item.type === 'end') {
      if (end) throw new Error('Backup chứa nhiều manifest kết thúc.');
      end = item as unknown as StreamBackupEnd;
      continue;
    }
    throw new Error('Backup chứa loại dòng không được hỗ trợ.');
  }

  if (!sawAnyLine) {
    throw new Error('Tệp backup streaming rỗng hoặc không có dữ liệu.');
  }
  if (!header || !end || end.chunks !== chunkIndex || end.records !== totalItems ||
    end.rootChecksum !== chain) {
    throw new Error('Manifest cuối backup không khớp; dữ liệu có thể bị thiếu hoặc bị sửa đổi.');
  }

  yield {
    type: 'complete',
    version: header.version,
    chunks: chunkIndex,
    records: totalItems,
    rootChecksum: chain,
  };
}

async function startStagedRestore(db: SqliteDatabase, restoreId: string) {
  sqliteSetMetadataValue(db, `restore:${restoreId}`, {
    restoreId,
    state: 'receiving',
    startedAt: new Date().toISOString(),
  });
}

async function finalizeStagedRestore(
  db: SqliteDatabase,
  restoreId: string,
  totalRecords: number,
  metadataValue: Record<string, unknown>,
) {
  const stagedCount = sqliteCountStagedRestore(db, restoreId);
  if (stagedCount !== totalRecords) {
    throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
  }
  sqliteSetMetadataValue(db, `restore:${restoreId}`, {
    restoreId,
    state: 'staged',
    records: totalRecords,
    ...metadataValue,
  });
}

/**
 * @returns {Promise<{ restoreId: string, records: number, chunks: number, rootChecksum: string, state: 'staged' }>}
 */
export async function stageKnowledgeRestore(file: ReadableBackupFile, {
  batchSize = 250,
  onProgress,
}: {
  batchSize?: number;
  onProgress?: BackupProgressCallback;
} = {}): Promise<StagedRestoreResult> {
  const remote = invokeBackup('stageKnowledgeRestore', [file, { batchSize, onProgress }]);
  if (remote) return remote;
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
    throw new RangeError('batchSize phải nằm trong khoảng 1–1.000.');
  }
  const db = await requireSqliteKnowledgeDb();
  const restoreId = createUniqueId('restore');
  let totalRecords = 0;
  let staged: StagedBackupEntry[] = [];
  let summary: StreamBackupComplete | null = null;
  let currentChunk = 0;

  await startStagedRestore(db, restoreId);
  onProgress?.({ stage: 'verify', processed: 0, total: 0, chunks: 0 });

  try {
    for await (const entry of iterateVerifiedStreamRecords(file)) {
      if (entry.type === 'complete') {
        summary = entry;
        break;
      }
      staged.push(entry.type === 'record' ? entry.record : entry.rawRecord);
      if (staged.length >= batchSize) {
        await putStagedBatch(db, restoreId, staged);
        totalRecords += staged.length;
        currentChunk += 1;
        staged = [];
        onProgress?.({ stage: 'stage', processed: totalRecords, total: 0, chunks: currentChunk });
      }
    }
    if (staged.length) {
      await putStagedBatch(db, restoreId, staged);
      totalRecords += staged.length;
      staged = [];
      onProgress?.({ stage: 'stage', processed: totalRecords, total: totalRecords, chunks: currentChunk });
    }
    if (!summary) {
      throw new Error('Backup streaming thiếu manifest kết thúc.');
    }

    await finalizeStagedRestore(db, restoreId, totalRecords, {
      version: summary.version,
      chunks: summary.chunks,
      rootChecksum: summary.rootChecksum,
    });
    return {
      restoreId,
      records: totalRecords,
      chunks: summary.chunks,
      rootChecksum: summary.rootChecksum,
      state: 'staged',
    };
  } catch (error) {
    return discardAfterRestoreFailure(restoreId, error);
  }
}

/**
 * @param {{ records: Record<string, unknown>[], history?: { versions?: Record<string, unknown>[], reviews?: Record<string, unknown>[] } }} snapshot
 * @param {{ batchSize?: number, onProgress?: (progress: { stage: string, processed: number, total: number }) => void }} [options]
 * @returns {Promise<{ restoreId: string, records: number, chunks: number, state: 'staged' }>}
 */
export async function stageKnowledgeRecordsRestore({
  records,
  history = {},
}: {
  records: unknown[];
  history?: { versions?: unknown[]; reviews?: unknown[] };
}, {
  batchSize = 250,
  onProgress,
}: {
  batchSize?: number;
  onProgress?: BackupProgressCallback;
} = {}): Promise<StagedRestoreResult> {
  const remote = invokeBackup('stageKnowledgeRecordsRestore', [
    { records, history },
    { batchSize, onProgress },
  ]);
  if (remote) return remote;
  if (!Array.isArray(records) || !Number.isInteger(batchSize) ||
    batchSize < 1 || batchSize > 1000) {
    throw new TypeError('Dữ liệu hoặc batchSize khôi phục không hợp lệ.');
  }
  const versions = history.versions ?? [];
  const reviews = history.reviews ?? [];
  if (!Array.isArray(versions) || !versions.every(isValidVersionRecord) ||
    !Array.isArray(reviews) || !reviews.every(isValidReviewProposal)) {
    throw new TypeError('Lịch sử kiến thức trong backup không hợp lệ.');
  }

  const versionRecords = versions as GenerationVersionRecord[];
  const reviewRecords = reviews as GenerationReviewProposal[];
  const expectedTotal = records.length + versionRecords.length + reviewRecords.length;
  const db = await requireSqliteKnowledgeDb();
  const restoreId = createUniqueId('restore');
  await startStagedRestore(db, restoreId);
  onProgress?.({ stage: 'stage', processed: 0, total: expectedTotal });

  let totalRecords = 0;
  let batch: StagedBackupEntry[] = [];
  const stage = async (record: StagedBackupEntry) => {
    batch.push(record);
    if (batch.length < batchSize) return;
    await putStagedBatch(db, restoreId, batch);
    totalRecords += batch.length;
    batch = [];
    onProgress?.({ stage: 'stage', processed: totalRecords, total: expectedTotal });
  };

  try {
    for (const rawRecord of records) {
      const candidate = asRecord(rawRecord);
      const source = candidate?.source;
      if (!candidate || typeof source !== 'string' || !KNOWLEDGE_SOURCES.includes(source as KnowledgeBackupSource)) {
        throw new Error('Backup chứa nguồn kiến thức không hợp lệ.');
      }
      await stage(normalizeKnowledgeRecord(candidate, source) as StagedBackupEntry);
    }
    for (const version of versionRecords) {
      await stage({
        source: 'version',
        id: JSON.stringify([version.source, version.recordId, version.versionId]),
        backupType: 'knowledge-version',
        version,
      });
    }
    for (const proposal of reviewRecords) {
      await stage({
        source: 'review',
        id: proposal.proposalId,
        backupType: 'knowledge-review',
        proposal,
      });
    }
    if (batch.length) {
      await putStagedBatch(db, restoreId, batch);
      totalRecords += batch.length;
      batch = [];
    }

    const chunks = Math.ceil(totalRecords / batchSize);
    await finalizeStagedRestore(db, restoreId, totalRecords, { chunks });
    return {
      restoreId,
      records: totalRecords,
      chunks,
      state: 'staged',
    };
  } catch (error) {
    return discardAfterRestoreFailure(restoreId, error);
  }
}

function deleteStagedRestoreRows(db: SqliteDatabase, restoreId: string) {
  return sqliteDeleteStagedRestoreRows(db, restoreId);
}

function cleanupCommittedRestore(db: SqliteDatabase, restoreId: string) {
  deleteStagedRestoreRows(db, restoreId);
  sqliteDeleteMetadataValue(db, 'restore:cleanup:' + restoreId);
}

export async function discardStagedKnowledgeRestore(restoreId: string) {
  const remote = invokeBackup('discardStagedKnowledgeRestore', [restoreId]);
  if (remote) return remote;
  if (typeof restoreId !== 'string' || !restoreId.startsWith('restore-')) return false;
  const db = await requireSqliteKnowledgeDb();
  deleteStagedRestoreRows(db, restoreId);
  sqliteDeleteMetadataValue(db, 'restore:' + restoreId);
  return true;
}

async function preserveUnreplacedSourcesAndLocalHistory({
  db,
  targetGenerationId,
  replaceSources,
  sourceCounts,
  pinnedGenerationId,
}: {
  db: SqliteDatabase;
  targetGenerationId: string;
  replaceSources: RestoreSources;
  sourceCounts: Record<string, number>;
  pinnedGenerationId: string | null;
}) {
  if (!pinnedGenerationId) {
    return { preservedRecords: 0, preservedVersions: 0, preservedReviews: 0 };
  }

  let preservedRecords = 0;
  for (const source of KNOWLEDGE_SOURCES) {
    if (replaceSources.includes(source)) continue;
    let afterId: string | null = null;
    while (true) {
      const page = sqliteGetPage(db, pinnedGenerationId, {
        source,
        afterId,
        limit: 200,
        approvedOnly: false,
      });
      if (page.records.length) {
        const res = await sqlitePutRecordsToGeneration(db, targetGenerationId, page.records, {
          source,
          conflictPolicy: 'skip',
          batchSize: Math.max(200, page.records.length),
          prenormalized: true,
        });
        preservedRecords += res.written;
        sourceCounts[source] = (sourceCounts[source] || 0) + res.written;
      }
      if (!page.hasMore) break;
      afterId = page.nextCursor;
    }
  }

  let preservedVersions = 0;
  let afterKey: string[] | null = null;
  while (true) {
    const page = sqliteGetVersionPage(db, pinnedGenerationId, { afterKey, limit: 500 });
    if (page.records.length) {
      const res = sqlitePutVersionsToGeneration(db, targetGenerationId, page.records, { ignoreConflicts: true });
      preservedVersions += res.written;
    }
    if (!page.hasMore) break;
    afterKey = page.nextCursor;
  }

  let preservedReviews = 0;
  let afterReviewId: string | null = null;
  while (true) {
    const page = sqliteGetReviewPage(db, pinnedGenerationId, { afterId: afterReviewId, limit: 500 });
    if (page.records.length) {
      const res = sqlitePutReviewProposalsToGeneration(db, targetGenerationId, page.records, { ignoreConflicts: true });
      preservedReviews += res.written;
    }
    if (!page.hasMore) break;
    afterReviewId = page.nextCursor;
  }

  return { preservedRecords, preservedVersions, preservedReviews };
}

/**
 * Streaming restore directly into an isolated `'building'` generation without
 * staging double-copies or blocking active reads/writes until atomic pointer switch.
 *
 * @param {Blob | File} file
 * @param {{
 *   batchSize?: number,
 *   replaceSources?: ('bundled' | 'custom' | 'learned' | 'pack')[],
 *   retainCount?: number,
 *   reason?: string,
 * }} [options]
 */
export async function restoreKnowledgeStreamToGeneration(file: ReadableBackupFile, {
  batchSize = 250,
  replaceSources = KNOWLEDGE_SOURCES,
  retainCount = 1,
  reason = 'streaming-restore',
}: RestoreStreamOptions = {}) {
  const remote = invokeBackup('restoreKnowledgeStreamToGeneration', [
    file,
    { batchSize, replaceSources, retainCount, reason },
  ]);
  if (remote) return remote;
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) {
    throw new RangeError('batchSize phải nằm trong khoảng 1–1.000.');
  }
  if (!Array.isArray(replaceSources) ||
    replaceSources.some((source) => !KNOWLEDGE_SOURCES.includes(source)) ||
    new Set(replaceSources).size !== replaceSources.length) {
    throw new TypeError('Nguồn kiến thức cần thay thế không hợp lệ.');
  }
  if (!Number.isInteger(retainCount) || retainCount < 0 || retainCount > 10) {
    throw new RangeError('retainCount phải nằm trong khoảng 0–10.');
  }

  if (file?.size != null && file.size > 0) {
    await checkStorageQuotaForBytes(file.size * 2, { safetyFactor: 1.0 });
  }

  const db = await requireSqliteKnowledgeDb();
  const currentCutover = sqliteReadCutoverConfig(db);
  const currentPointer = sqliteReadActivePointer(db);
  const pinnedGenerationId = currentCutover?.mode === 'generation' ? (currentPointer?.generationId || null) : null;

  const generationId = createUniqueId('gen-restore');
  sqliteCreateBuildingGeneration(db, {
    generationId,
    parentGenerationId: pinnedGenerationId,
    reason,
  });

  let recordBatch: StagedBackupEntry[] = [];
  let versionBatch: GenerationVersionRecord[] = [];
  let reviewBatch: GenerationReviewProposal[] = [];
  let summary: StreamBackupComplete | null = null;
  let expectedRecordCount = 0;
  let expectedVersionCount = 0;
  let expectedReviewCount = 0;
  const expectedSourceCounts = Object.fromEntries(KNOWLEDGE_SOURCES.map((source) => [source, 0]));

  const flushBatches = async () => {
    if (recordBatch.length) {
      const currentBatch = recordBatch;
      recordBatch = [];
      const res = await sqlitePutRecordsToGeneration(db, generationId, currentBatch, {
        conflictPolicy: 'skip',
        respectVerified: false,
        batchSize: Math.max(batchSize, currentBatch.length),
      });
      if (res.skipped > 0) {
        throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
      }
      expectedRecordCount += res.written;
    }
    if (versionBatch.length) {
      const currentBatch = versionBatch;
      versionBatch = [];
      const res = sqlitePutVersionsToGeneration(db, generationId, currentBatch);
      if (res.skipped > 0) {
        throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
      }
      expectedVersionCount += res.written;
    }
    if (reviewBatch.length) {
      const currentBatch = reviewBatch;
      reviewBatch = [];
      const res = sqlitePutReviewProposalsToGeneration(db, generationId, currentBatch);
      if (res.skipped > 0) {
        throw new Error('Backup chứa bản ghi hoặc lịch sử bị trùng.');
      }
      expectedReviewCount += res.written;
    }
  };

  try {
    for await (const entry of iterateVerifiedStreamRecords(file, { allowedSources: replaceSources })) {
      if (entry.type === 'complete') {
        summary = entry;
        break;
      }
      if (entry.type === 'version') {
        versionBatch.push(entry.version);
      } else if (entry.type === 'review') {
        reviewBatch.push(entry.proposal);
      } else {
        expectedSourceCounts[entry.source] += 1;
        recordBatch.push(entry.record);
      }
      if (recordBatch.length + versionBatch.length + reviewBatch.length >= batchSize) {
        await flushBatches();
      }
    }

    if (!summary) {
      throw new Error('Backup streaming không có manifest kết thúc.');
    }
    await flushBatches();

    const preserved = await preserveUnreplacedSourcesAndLocalHistory({
      db,
      targetGenerationId: generationId,
      replaceSources,
      sourceCounts: expectedSourceCounts,
      pinnedGenerationId,
    });
    expectedRecordCount += preserved.preservedRecords;
    expectedVersionCount += preserved.preservedVersions;
    expectedReviewCount += preserved.preservedReviews;

    const ready = await sqliteMarkGenerationReady(db, generationId, {
      expectedRecordCount,
      expectedVersionCount,
      expectedReviewCount,
      sourceCounts: expectedSourceCounts,
    });

    const completedAt = new Date().toISOString();
    const pointer = sqliteActivateGeneration(db, generationId, {
      activatedAt: completedAt,
      cutover: { reason },
      checkWriteBarrier: true,
      extraMetadataPuts: [{
        key: 'restore:last-success',
        value: {
          restoreId: generationId,
          generationId,
          records: summary.records,
          generationRecords: ready.recordCount,
          completedAt,
        },
      }],
    });

    try {
      sqliteCleanupOldGenerations(db, { retainCount });
    } catch {
      // Retention sweep failures do not roll back an already-activated generation.
    }

    return {
      committed: true,
      generationId,
      pointerRevision: pointer.revision,
      records: ready.recordCount,
      versionCount: ready.versionCount,
      reviewCount: ready.reviewCount,
      chunks: summary.chunks,
      rootChecksum: summary.rootChecksum,
    };
  } catch (error) {
    try {
      sqliteDeleteGenerationById(db, generationId);
    } catch {
      // Best-effort cleanup of the failed building generation.
    }
    throw error;
  }
}

async function commitStagedRestoreToGeneration(db: SqliteDatabase, restoreId: string, {
  replaceSources = KNOWLEDGE_SOURCES,
  retainCount = 1,
}: CommitStagedRestoreOptions = {}) {
  const currentCutover = sqliteReadCutoverConfig(db);
  const currentPointer = sqliteReadActivePointer(db);
  const pinnedGenerationId = currentCutover?.mode === 'generation' ? (currentPointer?.generationId || null) : null;

  const journal = sqliteGetMetadataValue(db, `restore:${restoreId}`) as RestoreJournal | null | undefined;
  if (!journal || journal.state !== 'staged') {
    throw new Error('Phiên khôi phục staging không hợp lệ hoặc chưa sẵn sàng.');
  }
  const stagedCount = sqliteCountStagedRestore(db, restoreId);
  if (stagedCount !== journal.records) {
    throw new Error('Số lượng bản ghi trong staging không khớp với manifest.');
  }

  const generationId = createUniqueId('gen-staged');
  sqliteCreateBuildingGeneration(db, {
    generationId,
    parentGenerationId: pinnedGenerationId,
    reason: 'staged-restore',
  });

  let expectedRecordCount = 0;
  let expectedVersionCount = 0;
  let expectedReviewCount = 0;
  const expectedSourceCounts = Object.fromEntries(KNOWLEDGE_SOURCES.map((source) => [source, 0]));

  try {
    let after: { source: string; id: string } | null = null;
    while (true) {
      const rows = sqliteReadStagedRestorePage(db, restoreId, after, 500);
      if (!rows.length) break;

      const records: StagedBackupEntry[] = [];
      const versions: GenerationVersionRecord[] = [];
      const reviews: GenerationReviewProposal[] = [];
      for (const row of rows) {
        const stagedRecord = row.record;
        if (stagedRecord.backupType === 'knowledge-version') {
          versions.push(stagedRecord.version as GenerationVersionRecord);
        } else if (stagedRecord.backupType === 'knowledge-review') {
          reviews.push(stagedRecord.proposal as GenerationReviewProposal);
        } else {
          const stagedSource = stagedRecord.source;
          if (typeof stagedSource !== 'string' || !replaceSources.includes(stagedSource)) {
            throw new Error(`Staging chứa nguồn "${String(stagedSource)}" không nằm trong danh sách thay thế.`);
          }
          expectedSourceCounts[stagedSource] += 1;
          records.push(stagedRecord as StagedBackupEntry);
        }
      }

      if (records.length) {
        const res = await sqlitePutRecordsToGeneration(db, generationId, records, {
          conflictPolicy: 'skip',
          respectVerified: false,
          batchSize: Math.max(250, records.length),
        });
        if (res.skipped > 0) throw new Error('Staging chứa bản ghi bị trùng.');
        expectedRecordCount += res.written;
      }
      if (versions.length) {
        const res = sqlitePutVersionsToGeneration(db, generationId, versions);
        if (res.skipped > 0) throw new Error('Staging chứa phiên bản bị trùng.');
        expectedVersionCount += res.written;
      }
      if (reviews.length) {
        const res = sqlitePutReviewProposalsToGeneration(db, generationId, reviews);
        if (res.skipped > 0) throw new Error('Staging chứa đề xuất rà soát bị trùng.');
        expectedReviewCount += res.written;
      }

      const last = rows[rows.length - 1];
      after = { source: last.source, id: last.id };
    }

    const preserved = await preserveUnreplacedSourcesAndLocalHistory({
      db,
      targetGenerationId: generationId,
      replaceSources,
      sourceCounts: expectedSourceCounts,
      pinnedGenerationId,
    });
    expectedRecordCount += preserved.preservedRecords;
    expectedVersionCount += preserved.preservedVersions;
    expectedReviewCount += preserved.preservedReviews;

    const ready = await sqliteMarkGenerationReady(db, generationId, {
      expectedRecordCount,
      expectedVersionCount,
      expectedReviewCount,
      sourceCounts: expectedSourceCounts,
    });
    const completedAt = new Date().toISOString();
    const pointer = sqliteActivateGeneration(db, generationId, {
      activatedAt: completedAt,
      cutover: { reason: 'staged-restore' },
      checkWriteBarrier: true,
      extraMetadataPuts: [
        {
          key: 'restore:last-success',
          value: { restoreId, generationId, records: journal.records, completedAt },
        },
        {
          key: `restore:cleanup:${restoreId}`,
          value: { restoreId, state: 'cleanup', completedAt },
        },
      ],
      deleteMetadataKeys: [`restore:${restoreId}`],
    });

    try {
      cleanupCommittedRestore(db, restoreId);
    } catch {
      // Staged-row cleanup failures do not roll back an activated generation.
    }
    try {
      sqliteCleanupOldGenerations(db, { retainCount });
    } catch {
      // Retention sweep failures do not roll back an already-activated generation.
    }
    return {
      restoreId,
      committed: true,
      generationId,
      previousGenerationId: pinnedGenerationId,
      pointerRevision: pointer.revision,
      records: ready.recordCount,
    };
  } catch (error) {
    try {
      sqliteDeleteGenerationById(db, generationId);
    } catch {
      // Best-effort cleanup of the failed building generation.
    }
    throw error;
  }
}

/**
 * @param {string} restoreId
 * @param {{ replaceSources?: ('bundled' | 'custom' | 'learned' | 'pack')[], retainCount?: number }} [options]
 */
export async function commitStagedKnowledgeRestore(restoreId: string, {
  replaceSources = KNOWLEDGE_SOURCES,
  retainCount = 1,
}: CommitStagedRestoreOptions = {}) {
  const remote = invokeBackup('commitStagedKnowledgeRestore', [
    restoreId,
    { replaceSources, retainCount },
  ]);
  if (remote) return remote;
  if (typeof restoreId !== 'string' || !restoreId.startsWith('restore-')) {
    throw new TypeError('Mã phiên khôi phục không hợp lệ.');
  }
  if (!Array.isArray(replaceSources) ||
    replaceSources.some((source) => !KNOWLEDGE_SOURCES.includes(source)) ||
    new Set(replaceSources).size !== replaceSources.length) {
    throw new TypeError('Nguồn kiến thức cần thay thế không hợp lệ.');
  }
  const db = await requireSqliteKnowledgeDb();
  sqliteAssertWriteBarrierClear(db);
  return commitStagedRestoreToGeneration(db, restoreId, {
    replaceSources,
    retainCount,
  });
}

export async function getKnowledgeRestoreStatus(restoreId: string): Promise<RestoreJournal> {
  const remote = invokeBackup('getKnowledgeRestoreStatus', [restoreId]);
  if (remote) return remote;
  const db = await requireSqliteKnowledgeDb();
  const journal = sqliteGetMetadataValue(db, `restore:${restoreId}`);
  return (journal && typeof journal === 'object' && !Array.isArray(journal)
    ? journal
    : null) as RestoreJournal;
}


export async function cleanupIncompleteKnowledgeRestores({ olderThanMs = 24 * 60 * 60 * 1000 }: { olderThanMs?: number } = {}) {
  const remote = invokeBackup('cleanupIncompleteKnowledgeRestores', [{ olderThanMs }]);
  if (remote) return remote;
  if (!Number.isFinite(olderThanMs) || olderThanMs < 0) {
    throw new RangeError('olderThanMs phải là số không âm.');
  }
  const db = await requireSqliteKnowledgeDb();
  const all = sqliteListMetadataEntries(db);
  const cutoff = Date.now() - olderThanMs;
  const journalValues = all
    .map((entry) => entry.value)
    .filter((value): value is RestoreJournal => Boolean(
      value && typeof value === 'object' && !Array.isArray(value)
    ));
  const staleIds = new Set(journalValues
    .filter((value) => value.state === 'receiving' &&
      Date.parse(value.startedAt || '') < cutoff)
    .map((value) => value.restoreId)
    .filter((id): id is string => typeof id === 'string'));
  const cleanupIds = new Set(journalValues
    .filter((value) => value.state === 'cleanup' && value.restoreId)
    .map((value) => value.restoreId)
    .filter((id): id is string => typeof id === 'string'));

  for (const restoreId of staleIds) {
    deleteStagedRestoreRows(db, restoreId);
    sqliteDeleteMetadataValue(db, 'restore:' + restoreId);
  }
  for (const restoreId of cleanupIds) {
    cleanupCommittedRestore(db, restoreId);
  }

  let cleanedGenerations = 0;
  {
    const pointer = sqliteReadActivePointer(db);
    const manifests = sqliteListGenerations(db);
    const manifestMap = new Map(manifests.map((manifest) => [manifest.generationId, manifest]));
    const activeId = pointer?.generationId || null;

    const genCleanupIds = new Set(all
      .filter((entry) => entry.key.startsWith(GENERATION_CLEANUP_PREFIX))
      .map((entry) => {
        const value = entry.value;
        const generationId = value && typeof value === 'object' && !Array.isArray(value)
          ? (value as { generationId?: unknown }).generationId
          : null;
        return typeof generationId === 'string' && generationId
          ? generationId
          : entry.key.slice(GENERATION_CLEANUP_PREFIX.length);
      })
      .filter((id): id is string => typeof id === 'string' && id.length > 0));

    const staleRestoreGenIds = manifests
      .filter((manifest) =>
        manifest.generationId !== activeId &&
        (
          manifest.state === 'deleting' ||
          (['building', 'validating'].includes(manifest.state) &&
            (manifest.reason === 'streaming-restore' || manifest.reason === 'staged-restore') &&
            Date.parse(manifest.createdAt || '') < cutoff)
        ))
      .map((manifest) => manifest.generationId);

    const targets = new Set([...genCleanupIds, ...staleRestoreGenIds]);
    for (const genId of targets) {
      if (genId === activeId) continue;
      if (manifestMap.has(genId)) {
        let deleted = false;
        try {
          deleted = sqliteDeleteGenerationById(db, genId);
        } catch {
          deleted = false;
        }
        if (deleted) cleanedGenerations += 1;
      } else if (genCleanupIds.has(genId)) {
        sqliteDeleteMetadataValue(db, `${GENERATION_CLEANUP_PREFIX}${genId}`);
        cleanedGenerations += 1;
      }
    }
  }

  return staleIds.size + cleanupIds.size + cleanedGenerations;
}

// ---- Backup orchestration and UI-facing management (merged from backupService.js) ----

async function loadKnowledgeHistory() {
  const [versions, reviews] = await Promise.all([
    collectPaginatedRecords((afterKey: string[] | null) => getKnowledgeVersionPage({ afterKey, limit: 500 })),
    collectPaginatedRecords((afterId: string | null) => getKnowledgeReviewPage({ afterId, limit: 500 })),
  ]);
  return { versions, reviews };
}

const BACKUP_EXPORT_PAGE_SIZE = 200;

async function readKnowledgeSourceRecords(source: string) {
  return collectPaginatedRecords((afterId: string | null) => getKnowledgePage({
    source,
    afterId,
    limit: BACKUP_EXPORT_PAGE_SIZE,
  }));
}

/**
 * @param {Record<string, unknown>} knowledgeData
 * @param {Storage} [storage]
 * @param {{ onProgress?: (progress: Record<string, unknown>) => void, onWarnings?: (warnings: string[]) => void }} [options]
 */
export async function exportFullBackup(
  knowledgeData: unknown,
  storage: StorageLike | null | undefined,
  {
    onProgress,
    onWarnings,
  }: {
    onProgress?: (progress: BackupProgressInfo) => void;
    onWarnings?: (warnings: string[]) => void;
  } = {},
) {
  let completed = 0;
  const totalSteps = 3;
  const track = async <T>(label: string, task: Promise<T>): Promise<T> => {
    onProgress?.({ stage: 'load', processed: completed, total: totalSteps, label });
    const value = await task;
    completed += 1;
    onProgress?.({ stage: 'load', processed: completed, total: totalSteps, label });
    return value;
  };
  const [customRecords, learnedRecords, history] = await Promise.all([
    track('Đang đọc kho tùy chỉnh...', readKnowledgeSourceRecords('custom')),
    track('Đang đọc kiến thức đã học...', readKnowledgeSourceRecords('learned')),
    track('Đang đọc lịch sử phiên bản và rà soát...', loadKnowledgeHistory()),
  ]);
  onProgress?.({ stage: 'pack', processed: totalSteps, total: totalSteps, label: 'Đang đóng gói tệp backup...' });
  const storageOverrides = {
    [CUSTOM_KNOWLEDGE_KEY]: customRecords,
    [CUSTOM_KNOWLEDGE_BASE_KEY]: null,
    [LEARNED_KEY]: learnedRecords,
  };
  const warnings: string[] = [];
  const backup = createFullBackup(knowledgeData, storage, storageOverrides, history, {
    onWarning: (warning: string) => warnings.push(warning),
  });
  if (warnings.length) {
    onWarnings?.(warnings);
  }
  return backup;
}

function exportStreamingBackup(options: {
  chunkSize?: number;
  onProgress?: BackupProgressCallback;
}) {
  return createKnowledgeBackupStream(options);
}

function stageStreamingBackup(file: ReadableBackupFile, options: {
  batchSize?: number;
  onProgress?: BackupProgressCallback;
}) {
  return stageKnowledgeRestore(file, options);
}

async function commitStreamingBackup(restoreId: string, options?: CommitStagedRestoreOptions) {
  return commitStagedKnowledgeRestore(restoreId, options);
}

function discardStreamingBackup(restoreId: string) {
  return discardStagedKnowledgeRestore(restoreId);
}

export { getGenerationCutoverConfig };

/**
 * @param {{
 *   storage: Record<string, unknown>,
 *   bundledKnowledge: { qaData: Record<string, unknown>[] },
 *   knowledgeHistory: { versions: Record<string, unknown>[], reviews: Record<string, unknown>[] },
 * }} backup
 * @param {Record<string, unknown>} currentKnowledge
 * @param {{ storage?: Storage, onProgress?: (progress: Record<string, unknown>) => void }} [options]
 */
export async function restoreFullBackupData(
  backup: FullBackupData,
  currentKnowledge: unknown,
  {
    storage,
    onProgress,
  }: {
    storage?: StorageLike | null;
    onProgress?: BackupProgressCallback;
  } = {},
) {
  void currentKnowledge;
  const previousLocalSnapshot = captureLocalBackupSnapshot(storage);
  if (!previousLocalSnapshot) {
    throw new Error('Không thể truy cập localStorage để chuẩn bị khôi phục backup.');
  }
  const restoredCustom = backup.storage[CUSTOM_KNOWLEDGE_KEY] ?? [];
  const restoredLearned = backup.storage[LEARNED_KEY] ?? [];
  if (!Array.isArray(restoredCustom) || !Array.isArray(restoredLearned)) {
    throw new TypeError('Backup thiếu danh sách kiến thức cần khôi phục.');
  }
  const stagedRecords = new Array(
    backup.bundledKnowledge.qaData.length + restoredCustom.length + restoredLearned.length,
  );
  let writeCursor = 0;
  const sourceLists: Array<[string, BackupRecord[]]> = [
    ['bundled', backup.bundledKnowledge.qaData],
    ['custom', restoredCustom],
    ['learned', restoredLearned],
  ];
  for (const [source, list] of sourceLists) {
    for (let index = 0; index < list.length; index += 1) {
      const record = list[index];
      stagedRecords[writeCursor] = record.source === source ? record : { ...record, source };
      writeCursor += 1;
    }
  }
  const staged = await stageKnowledgeRecordsRestore({
    records: stagedRecords,
    history: backup.knowledgeHistory,
  }, {
    onProgress,
  });

  let committedResult: Awaited<ReturnType<typeof commitStagedKnowledgeRestore>> | null = null;
  try {
    onProgress?.({
      stage: 'commit',
      processed: staged.records,
      total: staged.records,
      label: 'Đang áp dụng dữ liệu khôi phục vào kho kiến thức...',
    });
    committedResult = await commitStagedKnowledgeRestore(staged.restoreId, {
      replaceSources: ['bundled', 'custom', 'learned'],
      retainCount: 1,
    });
    if (!restoreFullBackup(backup, storage)) {
      throw new Error('Không thể ghi dữ liệu hội thoại/cài đặt vào localStorage.');
    }
    return {
      committed: true,
      stagedRecords: staged.records,
      generationId: committedResult.generationId,
    };
  } catch (restoreError) {
    const rollbackFailures: string[] = [];
    if (!restoreLocalBackupSnapshot(previousLocalSnapshot, storage)) {
      rollbackFailures.push('không thể khôi phục localStorage');
    }
    if (committedResult?.committed) {
      if (committedResult.previousGenerationId) {
        await rollbackActiveGeneration(committedResult.previousGenerationId).catch((error) => {
          rollbackFailures.push(formatErrorMessage(error, 'không thể hoàn tác Generation'));
        });
      }
    } else {
      await discardStagedKnowledgeRestore(staged.restoreId).catch((error) => {
        rollbackFailures.push(formatErrorMessage(error, 'không thể dọn dữ liệu staging'));
      });
    }
    if (rollbackFailures.length) {
      throw new Error(
        `Khôi phục backup thất bại; ${rollbackFailures.join('; ')}. ` +
        `Lỗi gốc: ${formatErrorMessage(restoreError)}`,
        { cause: restoreError }
      );
    }
    throw restoreError;
  }
}

export function createBackupManagement({
  knowledgeData,
  setKnowledgeSnapshot,
  setMessages,
  refreshAfterFullRestore,
  refreshLearnedKnowledge,
  refreshReviewProposals,
  clearExportReview,
  appendBotReply,
  setBackupProgress,
  setBackupNotice,
  setPendingBackupConfirm,
  setShowLearningManager,
}: BackupManagementOptions) {
  let activePendingBackup: PendingBackup | null = null;
  let isCommitting = false;

  const reportBackupProgress = (progress: BackupProgressInfo | null) => {
    setBackupProgress?.(progress ? { active: true, ...progress } : null);
  };

  const handleBackupExport = async () => {
    setBackupNotice?.(null);
    reportBackupProgress({
      stage: 'load',
      processed: 0,
      total: 3,
      label: 'Đang chuẩn bị dữ liệu backup...',
    });
    try {
      const exportWarnings: string[] = [];
      const backup = await exportFullBackup(knowledgeData, undefined, {
        onProgress: (progress: BackupProgressInfo) => reportBackupProgress(progress),
        onWarnings: (warnings: string[]) => exportWarnings.push(...warnings),
      });
      await downloadJsonFileAsync(backup, 'demi-backup.json');
      const baseMessage = 'Đã tạo backup Demi đầy đủ: dữ liệu gốc, kiến thức đã học, kho tùy chỉnh, hội thoại, câu hỏi chưa biết, lịch sử và cài đặt.';
      const warningNote = exportWarnings.length
        ? `\n\nLưu ý nhẹ: Một số dữ liệu cũ đã được tự động chuẩn hóa hoặc lọc bỏ khi đóng gói (${exportWarnings.join('; ')}).`
        : '';
      if (exportWarnings.length) {
        setBackupNotice?.({
          type: 'warning',
          title: 'Lưu ý nhẹ khi xuất backup',
          message: `Một số bản ghi lỗi hoặc dữ liệu cũ đã được lọc bỏ/chuẩn hóa trong tệp xuất (${exportWarnings.join('; ')}). Dữ liệu gốc trên thiết bị vẫn được giữ nguyên.`,
          warnings: exportWarnings,
        });
      }
      appendBotReply(`${baseMessage}${warningNote}`);
    } catch (error) {
      appendBotReply(`Không tạo được backup: ${formatErrorMessage(error)}`);
    } finally {
      reportBackupProgress(null);
    }
  };

  const handleStreamingBackupExport = async () => {
    try {
      const filePicker = window as Window & { showSaveFilePicker?: (options: SaveFilePickerOptions) => Promise<SaveFilePickerHandle> };
      if (typeof filePicker.showSaveFilePicker !== 'function') {
        throw new Error('Trình duyệt chưa hỗ trợ ghi tệp streaming trực tiếp. Hãy dùng Chrome hoặc Edge bản mới.');
      }
      const handle = await filePicker.showSaveFilePicker({
        suggestedName: 'demi-knowledge-backup.ndjson',
        types: [{ description: 'Demi streaming backup', accept: { 'application/x-ndjson': ['.ndjson'] } }],
      });
      reportBackupProgress({
        stage: 'stream-export',
        processed: 0,
        total: 0,
        label: 'Đang xuất backup streaming và tính checksum...',
      });
      const writable = await handle.createWritable();
      await exportStreamingBackup({
        onProgress: (progress: BackupProgressInfo) => {
          const processed = Number(progress?.processed) || 0;
          const total = Number(progress?.total) || 0;
          const chunks = Number(progress?.chunks) || 0;
          reportBackupProgress({
            stage: 'stream-export',
            processed,
            total,
            label: `Đang xuất backup streaming (${formatLocaleCount(processed)}${total ? `/${formatLocaleCount(total)}` : ''} bản ghi · ${formatLocaleCount(chunks)} chunk)...`,
          });
        },
      }).pipeTo(writable);
      appendBotReply('Đã xuất backup streaming cho toàn bộ kho kiến thức và xác minh checksum từng chunk.');
    } catch (error) {
      if ((error as { name?: string } | null)?.name === 'AbortError') return;
      appendBotReply(`Không tạo được backup streaming: ${formatErrorMessage(error)}`);
    } finally {
      reportBackupProgress(null);
    }
  };

  const commitPendingFullBackup = async (pending: FullBackupPending) => {
    let committed = false;
    reportBackupProgress({
      stage: 'stage',
      processed: 0,
      total: pending.summary.original + pending.summary.learned,
      label: 'Đang chuẩn bị khôi phục backup Demi...',
    });
    try {
      await restoreFullBackupData(pending.backup, knowledgeData, {
        onProgress: (progress: BackupProgressInfo) => reportBackupProgress(progress),
      });
      committed = true;
      activePendingBackup = null;
      setPendingBackupConfirm?.(null);
      const signature = pending.signature ?? createKnowledgeSignature(pending.backup.bundledKnowledge);
      setKnowledgeSnapshot({ data: pending.backup.bundledKnowledge as BundledKnowledgeData, signature });
      setMessages(loadChatHistory());
      await refreshAfterFullRestore();
      clearExportReview();
      appendBotReply('Đã khôi phục backup Demi thành công. Toàn bộ dữ liệu được nạp lại và vẫn có thể sử dụng khi không có kết nối mạng.');
      return true;
    } catch (error) {
      appendBotReply(committed
        ? `Backup đã được khôi phục nhưng không làm mới được giao diện: ${formatErrorMessage(error)}`
        : `Không nhập được backup: ${formatErrorMessage(error)}`);
      return false;
    } finally {
      reportBackupProgress(null);
    }
  };

  const commitPendingStreamingBackup = async (pending: StreamingBackupPending) => {
    let committed = false;
    reportBackupProgress({
      stage: 'commit',
      processed: pending.staged.records,
      total: pending.staged.records,
      label: 'Đang áp dụng backup streaming vào kho kiến thức...',
    });
    try {
      await commitStreamingBackup(pending.staged.restoreId);
      committed = true;
      await refreshLearnedKnowledge();
      await refreshReviewProposals();
      activePendingBackup = null;
      setPendingBackupConfirm?.(null);
      appendBotReply('Đã khôi phục kho kiến thức từ backup streaming trong một transaction SQLite nguyên tử. Lịch sử phiên bản và đề xuất rà soát được giữ lại hoặc bổ sung, không bị xóa.');
      return true;
    } catch (error) {
      let reportedError = error;
      if (!committed && pending.staged?.restoreId) {
        try {
          await discardStreamingBackup(pending.staged.restoreId);
        } catch (cleanupError) {
          reportedError = new Error(
            `Không thể dọn dữ liệu khôi phục tạm: ${formatErrorMessage(cleanupError)}`,
            { cause: error }
          );
        }
      }
      activePendingBackup = null;
      setPendingBackupConfirm?.(null);
      appendBotReply(committed
        ? `Backup streaming đã được khôi phục nhưng không làm mới được giao diện: ${formatErrorMessage(reportedError)}`
        : `Không khôi phục được backup streaming; dữ liệu đang hoạt động được giữ nguyên: ${formatErrorMessage(reportedError)}`);
      return false;
    } finally {
      reportBackupProgress(null);
    }
  };

  const confirmPendingBackup = async (pendingArg?: PendingBackup | null) => {
    if (isCommitting) return false;
    const pending = pendingArg || activePendingBackup;
    if (!pending) return false;
    isCommitting = true;
    try {
      if (pending.kind === 'full-backup') {
        return await commitPendingFullBackup(pending);
      }
      if (pending.kind === 'streaming-backup') {
        return await commitPendingStreamingBackup(pending);
      }
      return false;
    } finally {
      isCommitting = false;
    }
  };

  const cancelPendingBackup = async (pendingArg?: PendingBackup | null) => {
    if (isCommitting) return;
    const pending = pendingArg || activePendingBackup;
    activePendingBackup = null;
    setPendingBackupConfirm?.(null);
    if (pending?.kind === 'streaming-backup' && pending.staged?.restoreId) {
      await discardStreamingBackup(pending.staged.restoreId).catch(() => {});
    }
  };

  const discardSupersededPendingBackup = () => {
    if (activePendingBackup?.kind === 'streaming-backup' && activePendingBackup.staged?.restoreId) {
      const staleRestoreId = activePendingBackup.staged.restoreId;
      void discardStreamingBackup(staleRestoreId).catch(() => {});
    }
    activePendingBackup = null;
  };

  const handleStreamingBackupImport = async (event: BackupImportEvent) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file || isCommitting) {
      input.value = '';
      return;
    }
    let staged: StagedRestoreResult | undefined;
    reportBackupProgress({
      stage: 'stage',
      processed: 0,
      total: 0,
      label: 'Đang đọc và xác minh checksum backup streaming...',
    });
    try {
      staged = await stageStreamingBackup(file, {
        onProgress: (progress: BackupProgressInfo) => {
          const records = Number(progress?.records ?? progress?.processed) || 0;
          const total = Number(progress?.total) || records;
          const chunks = Number(progress?.chunks) || 0;
          reportBackupProgress({
            stage: 'stage',
            processed: records,
            total,
            label: `Đang xác minh backup streaming (${formatLocaleCount(records)} bản ghi · ${formatLocaleCount(chunks)} chunk)...`,
          });
        },
      });
      const pending: PendingBackup = {
        kind: 'streaming-backup',
        fileName: file.name,
        staged,
      };
      if (setPendingBackupConfirm) {
        discardSupersededPendingBackup();
        activePendingBackup = pending;
        setPendingBackupConfirm(pending);
        setShowLearningManager?.(true);
        return;
      }
      const confirmed = window.confirm(
        `Đã kiểm tra backup streaming.\n- Bản ghi và lịch sử: ${staged.records}\n- Chunk: ${staged.chunks}\n- SHA-256 root: ${staged.rootChecksum}\n\nKhôi phục thay bản ghi kiến thức hiện tại; lịch sử phiên bản và rà soát trong backup được bổ sung, còn lịch sử sẵn có được giữ lại. Tiếp tục?`
      );
      if (!confirmed) {
        await discardStreamingBackup(staged.restoreId);
        return;
      }
      await commitPendingStreamingBackup(pending);
    } catch (error) {
      let reportedError = error;
      if (staged?.restoreId) {
        try {
          await discardStreamingBackup(staged.restoreId);
        } catch (cleanupError) {
          reportedError = new Error(
            `Không thể dọn dữ liệu khôi phục tạm: ${formatErrorMessage(cleanupError)}`,
            { cause: error }
          );
        }
      }
      appendBotReply(`Không khôi phục được backup streaming; dữ liệu đang hoạt động được giữ nguyên: ${formatErrorMessage(reportedError)}`);
    } finally {
      reportBackupProgress(null);
      input.value = '';
    }
  };

  const handleBackupImport = async (event: BackupImportEvent) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file || isCommitting) {
      input.value = '';
      return;
    }
    reportBackupProgress({
      stage: 'load',
      processed: 0,
      total: 1,
      label: 'Đang đọc và kiểm tra tệp backup JSON...',
    });
    try {
      if (file.size <= 0) throw new Error('Tệp backup rỗng hoặc không có dữ liệu.');
      if (file.size > MAX_KNOWLEDGE_PACK_BYTES) throw new Error('Tệp vượt quá giới hạn 32 MB.');
      const backup = parseFullBackup(await file.text());
      const summary = {
        schemaVersion: backup.schemaVersion,
        original: backup.bundledKnowledge.qaData.length,
        learned: Array.isArray(backup.storage[LEARNED_KEY]) ? backup.storage[LEARNED_KEY].length : 0,
        unknown: Array.isArray(backup.storage[UNKNOWN_QUESTIONS_KEY]) ? backup.storage[UNKNOWN_QUESTIONS_KEY].length : 0,
        chat: Array.isArray(backup.storage[CHAT_STORAGE_KEY]) ? backup.storage[CHAT_STORAGE_KEY].length : 0,
        versions: backup.knowledgeHistory.versions.length,
        reviews: backup.knowledgeHistory.reviews.length,
      };
      const pending: PendingBackup = {
        kind: 'full-backup',
        fileName: file.name,
        backup,
        summary,
      };
      if (setPendingBackupConfirm) {
        discardSupersededPendingBackup();
        activePendingBackup = pending;
        setPendingBackupConfirm(pending);
        setShowLearningManager?.(true);
        return;
      }
      const confirmed = window.confirm(
        `Khôi phục backup Demi phiên bản ${summary.schemaVersion}?\n- Kiến thức gốc: ${summary.original}\n- Kiến thức đã học: ${summary.learned}\n- Câu hỏi chưa biết: ${summary.unknown}\n- Hội thoại: ${summary.chat}\n- Phiên bản kiến thức: ${summary.versions}\n- Đề xuất rà soát: ${summary.reviews}\n\nDữ liệu hiện tại sẽ được thay bằng dữ liệu trong backup; lịch sử đã có được giữ và gộp. Bạn muốn tiếp tục?`
      );
      if (!confirmed) return;
      await confirmPendingBackup(pending);
    } catch (error) {
      appendBotReply(`Không nhập được backup: ${formatErrorMessage(error)}`);
    } finally {
      reportBackupProgress(null);
      input.value = '';
    }
  };

  return {
    handleBackupExport,
    handleStreamingBackupExport,
    handleStreamingBackupImport,
    handleBackupImport,
    confirmPendingBackup,
    cancelPendingBackup,
  };
}
