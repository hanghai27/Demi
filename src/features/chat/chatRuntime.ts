import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  createKnowledgeExportReportAsync,
  downloadJsonFileAsync,
  getKnowledgeOverrides,
  parseKnowledgeFile,
  resolveKnowledgeExportConflicts,
  formatErrorMessage,
  formatLocaleCount,
  getRecordDisplayQuestion,
  isSkipConflictResolution,
  normalizeRecordVerification,
  normalizeText,
  pickRecordVerification,
  sha256Hex,
  sha256HexSync,
  stampVerifiedRecord,
  yieldToMainThread,
  type UnknownRecord,
  type ExportProgressInfo,
  type KnowledgeExportReport,
  clearChatHistory,
  loadChatHistory,
  loadUnknownQuestions,
  purgeDeprecatedKnowledgeLocalStorage,
  recordUnknownQuestion,
  saveChatHistory,
  computeQueryCoverage,
  createAbortError,
  extractDocumentIdentifiers,
  extractKeywords,
  foldVietnameseText,
  formatKnowledgeSourceLabel,
  getSurrogateSafeSliceIndex,
  normalizeSearchText,
  sliceTextHeadSafe,
  tokenizeDemfText,
  KNOWLEDGE_SOURCES,
  MAX_KNOWLEDGE_PACK_BYTES,
  MAX_KNOWLEDGE_PACK_RECORDS,
} from '../../utils/coreUtils.ts';
import {
  calculateSimilarity,
  findBestAnswer,
  DEFAULT_LLM_MODEL,
  DEFAULT_LLM_MODEL_ID,
  LLM_ERROR_PREFIX,
  LLM_IDLE_UNLOAD_MS,
  LLM_MEMORY_EXHAUSTED_CODE,
  LLM_MEMORY_EXHAUSTED_NOTE,
  normalizeConversationHistory,
  type KnowledgeEntry,
} from '../../engines/engines.ts';
import {
  deleteKnowledgeRecord,
  getKnowledgeMetadata,
  getKnowledgeRecordsByIds,
  putKnowledgeRecords,
  replaceKnowledgePack,
  setKnowledgeMetadata,
  getAllCustomKnowledge,
  getAllLearnedKnowledge,
  replaceAllCustomKnowledge,
  replaceAllLearnedKnowledge,
  type GenerationKnowledgeRecord,
  getCustomKnowledgeCount,
  getGenerationCutoverStatus,
  getLearnedKnowledgeCount,
  getLearnedKnowledgePage,
  getPendingLearnedKnowledgeReviews,
  openKnowledgeDatabase,
  replaceKnowledgeSource,
  rollbackActiveGeneration,
  searchKnowledgeCandidates,
  searchKnowledgeHybridCandidates,
  cleanupIncompleteKnowledgeRestores,
  SQLITE_SCHEMA_VERSION,
} from '../../infrastructure/knowledgeStore.ts';
import {
  createKnowledgeSearchClient,
  createLLMClient,
  isSearchClientDisposedError,
  recycleKnowledgeWorker,
} from '../../infrastructure/workers/workerClients.ts';

// === Section 1: Knowledge Pack & Verified Export Controller ===
export type { ExportProgressInfo };
export { sha256Hex };


interface KnowledgePackManifest extends UnknownRecord {
  packId: string;
  recordCount: number;
  format: string;
  sha256: string;
  locale: string;
  categoryId: string;
  version?: string;
}

interface KnowledgePackFileLike {
  size: number;
  arrayBuffer: () => Promise<ArrayBuffer>;
}

interface ImportFileLike {
  name?: string;
  size: number;
  text: () => Promise<string>;
}

interface ImportEventLike {
  currentTarget: {
    files?: ArrayLike<ImportFileLike> | null;
    value: string;
  };
}

interface KnowledgeSearchClientLike {
  installPack?: (manifest: unknown, file: unknown) => Promise<unknown>;
  [key: string]: unknown;
}

interface VerifiedExportData extends UnknownRecord {
  qaData?: unknown;
  demiResolution?: UnknownRecord;
}

interface ExportTaskResult {
  report: KnowledgeExportReport;
  verifiedData: VerifiedExportData | null;
}

interface ExportTaskOptions {
  onProgress?: (progress: { stage: string; processed: number; total: number }) => void;
  signal?: AbortSignal;
  chunkSize?: number;
  yieldBetweenChunks?: boolean;
}

interface PendingExportConfirm {
  verifiedData?: VerifiedExportData;
  [key: string]: unknown;
}

interface KnowledgeControllerOptions {
  knowledgeData: UnknownRecord;
  baseDataSignature?: string;
  searchClientRef: { current: unknown };
  indexReadyRef: { current: boolean };
  setIsDataLoading: (loading: boolean) => void;
  setExportReview: (review: UnknownRecord | null) => void;
  setShowLearningManager: (open: boolean) => void;
  appendBotReply: (message: string) => void;
  refreshLearnedKnowledge?: () => Promise<unknown>;
  setExportProgress?: (progress: UnknownRecord | null) => void;
  setPendingExportConfirm?: (pending: UnknownRecord | null) => void;
}

const EXPORT_RESOLUTIONS_METADATA_KEY = 'knowledge-export-resolutions-v1';
type ExportVerificationIds = {
  baseIds?: Set<string> | null;
  learnedIds?: Set<string> | null;
  chunkSize?: number;
};

const KNOWLEDGE_RESOLUTION_SCHEMA_VERSION = 1;
const RESOLUTION_ACTIONS = ['replace', 'keep_separate', 'keep_existing', 'skip'];

function normalizeResolutionRecord(item: unknown) {
  const source = item as UnknownRecord | null | undefined;
  const learnedId = source?.learnedId;
  const previousQuestion = source?.previousQuestion;
  const deletedRecordId = source?.deletedRecordId;
  const rawAction = source?.action === 'keep_learned' ? 'replace' : (source?.action || 'replace');
  const record = {
    action: rawAction,
    recordId: source?.recordId,
    ...(typeof learnedId === 'string' && learnedId.trim() ? { learnedId: learnedId.trim() } : {}),
    question: source?.question,
    ...(typeof previousQuestion === 'string' && previousQuestion.trim()
      ? { previousQuestion: previousQuestion.trim() }
      : {}),
    previousAnswer: source?.previousAnswer,
    selectedAnswer: source?.selectedAnswer ?? null,
    ...(source?.deleteOld ? { deleteOld: true } : {}),
    ...(typeof deletedRecordId === 'string' && deletedRecordId.trim()
      ? { deletedRecordId: deletedRecordId.trim() }
      : {}),
  };
  return record;
}

function buildExportVerificationOptions(baseData: unknown, entries: readonly UnknownRecord[]) {
  const baseQaData = (baseData as UnknownRecord | null | undefined)?.qaData;
  const baseIds = new Set<string>(
    (Array.isArray(baseQaData) ? baseQaData : [])
      .map((item) => (item as UnknownRecord | null | undefined)?.id)
      .filter((id): id is string => typeof id === 'string' && Boolean(id.trim())),
  );
  const learnedIds = new Set<string>(
    (Array.isArray(entries) ? entries : [])
      .map((item) => item?.id)
      .filter((id): id is string => typeof id === 'string' && Boolean(id.trim())),
  );
  return { baseIds, learnedIds };
}


function stampExportedEntry(
  entry: unknown,
  resolutionActionById: Map<string, unknown>,
  baseIds: Set<string> | null,
  learnedIds: Set<string> | null,
) {
  if (!entry || typeof entry !== 'object') return entry;
  const record = entry as UnknownRecord;
  const { verified, conflictResolution } = normalizeRecordVerification(record);
  if (verified && conflictResolution) {
    return record.verified === true && record.conflictResolution === conflictResolution
      ? entry
      : stampVerifiedRecord(record, conflictResolution);
  }

  const id = typeof record.id === 'string' ? record.id.trim() : '';
  const resolvedAction = id ? resolutionActionById.get(id) : null;
  if (resolvedAction) {
    return stampVerifiedRecord(record, resolvedAction);
  }
  if (learnedIds?.has(id)) {
    return stampVerifiedRecord(record, conflictResolution || 'replace');
  }
  if (baseIds?.has(id)) {
    return stampVerifiedRecord(record, conflictResolution || 'keep_existing');
  }
  return stampVerifiedRecord(record, conflictResolution || 'replace');
}

async function stampExportedQaDataAsync(
  qaData: readonly UnknownRecord[],
  resolutions: readonly UnknownRecord[] = [],
  { baseIds = null, learnedIds = null, chunkSize = 2000 }: ExportVerificationIds = {},
) {
  const resolutionActionById = new Map<string, unknown>();
  if (Array.isArray(resolutions)) {
    for (const item of resolutions) {
      if (item && typeof item.recordId === 'string' && item.recordId.trim() && item.action) {
        resolutionActionById.set(item.recordId.trim(), item.action);
      }
    }
  }

  const stamped: unknown[] = new Array(qaData.length);
  for (let index = 0; index < qaData.length; index += 1) {
    stamped[index] = stampExportedEntry(qaData[index], resolutionActionById, baseIds, learnedIds);
    if ((index + 1) % chunkSize === 0 && index + 1 < qaData.length) {
      await yieldToMainThread();
    }
  }
  return stamped;
}

export async function createVerifiedKnowledgeExport(
  data: UnknownRecord,
  resolutions: readonly UnknownRecord[] = [],
  options: ExportVerificationIds = {},
): Promise<VerifiedExportData> {
  const qaDataValue = data.qaData;
  const stampedQaData = Array.isArray(qaDataValue)
    ? await stampExportedQaDataAsync(qaDataValue, resolutions, options)
    : qaDataValue;
  const output: UnknownRecord = { ...data, qaData: stampedQaData };
  delete output.demiResolution;
  if (!Array.isArray(resolutions) || resolutions.length === 0) return output as VerifiedExportData;
  const records = resolutions.map(normalizeResolutionRecord);
  const payload = JSON.stringify({ qaData: output.qaData, resolutions: records });
  const checksum = await sha256Hex(payload);
  return {
    ...output,
    demiResolution: {
      schemaVersion: KNOWLEDGE_RESOLUTION_SCHEMA_VERSION,
      algorithm: 'SHA-256',
      checksum,
      resolutions: records,
    },
  };
}

export async function prepareVerifiedExportReport(
  baseData: unknown,
  entries: readonly UnknownRecord[],
  options: ExportTaskOptions = {},
): Promise<ExportTaskResult> {
  const report = await createKnowledgeExportReportAsync(baseData, entries, options);
  let verifiedData: VerifiedExportData | null = null;
  if (!report.conflicts.length) {
    options.onProgress?.({ stage: 'sign', processed: entries.length, total: entries.length });
    verifiedData = await createVerifiedKnowledgeExport(
      report.data,
      report.resolutions,
      buildExportVerificationOptions(baseData, entries),
    );
  }
  return { report, verifiedData };
}

export async function resolveVerifiedExportReport(
  baseData: unknown,
  entries: readonly UnknownRecord[],
  choices: unknown,
  precomputedReport: KnowledgeExportReport | null = null,
  onProgress: ((progress: ExportProgressInfo) => void) | null = null,
): Promise<ExportTaskResult> {
  const total = Array.isArray(entries) ? entries.length : 0;
  onProgress?.({ stage: 'resolve', processed: 0, total });
  const report = resolveKnowledgeExportConflicts(baseData, entries, choices, precomputedReport);
  let verifiedData: VerifiedExportData | null = null;
  if (!report.conflicts.length) {
    onProgress?.({ stage: 'sign', processed: total, total });
    verifiedData = await createVerifiedKnowledgeExport(
      report.data,
      report.resolutions,
      buildExportVerificationOptions(baseData, entries),
    );
  }
  return { report, verifiedData };
}

export async function verifyKnowledgeExportResolution(data: UnknownRecord | null | undefined) {
  const manifest = data?.demiResolution;
  if (manifest === undefined) return { verified: false, legacy: true, resolutions: [] };
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new Error('Thông tin xác minh quyết định xung đột trong demi-knowledge.json không hợp lệ.');
  }
  const manifestRecord = manifest as UnknownRecord;
  const manifestResolutions = manifestRecord.resolutions;
  if (manifestRecord.schemaVersion !== KNOWLEDGE_RESOLUTION_SCHEMA_VERSION ||
    manifestRecord.algorithm !== 'SHA-256' ||
    !/^[a-f0-9]{64}$/i.test((manifestRecord.checksum as string | undefined) || '') ||
    !Array.isArray(manifestResolutions) || manifestResolutions.length > 100000) {
    throw new Error('Thông tin xác minh quyết định xung đột trong demi-knowledge.json không hợp lệ.');
  }
  const qaDataValue = data?.qaData;
  if (!Array.isArray(qaDataValue)) {
    throw new Error('Dữ liệu qaData không hợp lệ để xác minh chữ ký SHA-256.');
  }
  const ids = new Map<unknown, UnknownRecord>(
    qaDataValue.map((entry) => [(entry as UnknownRecord).id, entry as UnknownRecord]),
  );
  const deletedRecordIds = new Set(
    manifestResolutions
      .filter((entry) => entry && entry.action !== 'skip' && entry.deleteOld &&
        typeof entry.deletedRecordId === 'string' && entry.deletedRecordId.trim())
      .map((entry) => entry.deletedRecordId)
  );
  const finalResolutionByRecordId = new Map<unknown, UnknownRecord>();
  for (const item of manifestResolutions) {
    if (!item || !RESOLUTION_ACTIONS.includes(item.action) ||
      typeof item.recordId !== 'string' || !item.recordId.trim() ||
      typeof item.question !== 'string' || !item.question.trim() ||
      typeof item.previousAnswer !== 'string' ||
      (item.learnedId !== undefined && (typeof item.learnedId !== 'string' || !item.learnedId.trim())) ||
      (item.previousQuestion !== undefined && (typeof item.previousQuestion !== 'string' || !item.previousQuestion.trim())) ||
      (item.deleteOld !== undefined && item.deleteOld !== true) ||
      (item.deletedRecordId !== undefined && (typeof item.deletedRecordId !== 'string' || !item.deletedRecordId.trim())) ||
      (item.action === 'skip'
        ? (item.selectedAnswer !== null || Boolean(item.deleteOld) || Boolean(item.deletedRecordId))
        : (typeof item.selectedAnswer !== 'string' || !item.selectedAnswer.trim()))) {
      throw new Error('Bản ghi xác minh xung đột bị sai cấu trúc.');
    }
    if (item.action !== 'skip') {
      if (deletedRecordIds.has(item.recordId)) {
        if (ids.has(item.recordId)) {
          throw new Error('Bản ghi cũ được đánh dấu xóa vẫn tồn tại trong tệp; tệp có thể đã bị sửa hoặc hỏng.');
        }
        finalResolutionByRecordId.delete(item.recordId);
      } else {
        finalResolutionByRecordId.set(item.recordId, item);
      }
      if (item.deletedRecordId && item.deletedRecordId !== item.recordId && ids.has(item.deletedRecordId)) {
        throw new Error('Bản ghi cũ được đánh dấu xóa vẫn tồn tại trong tệp; tệp có thể đã bị sửa hoặc hỏng.');
      }
    }
  }
  for (const [recordId, item] of finalResolutionByRecordId.entries()) {
    const selected = ids.get(recordId);
    if (!selected || selected.answer !== item.selectedAnswer) {
      throw new Error('Câu trả lời đã chọn không khớp dữ liệu trong tệp; tệp có thể đã bị sửa hoặc hỏng.');
    }
  }
  const payload = JSON.stringify({ qaData: qaDataValue, resolutions: manifestResolutions });
  const actual = await sha256Hex(payload);
  if (actual.toLowerCase() !== (manifestRecord.checksum as string).toLowerCase()) {
    throw new Error('Checksum SHA-256 của quyết định xung đột không khớp; từ chối nhập tệp.');
  }
  return { verified: true, legacy: false, resolutions: manifestResolutions };
}

export const KNOWLEDGE_PACK_SCHEMA_VERSION = 1;
const PACK_PROVENANCE_TYPES = new Set([
  'official',
  'publication',
  'documentation',
  'authored',
  'expert_review',
]);

export interface BuildKnowledgePackOptions {
  packId?: string;
  locale?: string;
  categoryId?: string;
  version?: string;
}

export function validatePackRecords<TRecord extends UnknownRecord>(
  records: readonly TRecord[],
  packId = '',
): readonly TRecord[] {
  if (!Array.isArray(records) || records.length === 0 || records.length > MAX_KNOWLEDGE_PACK_RECORDS) {
    throw new Error(`Nguồn dữ liệu phải có từ 1 đến ${MAX_KNOWLEDGE_PACK_RECORDS} bản ghi.`);
  }

  const ids = new Set<string>();
  const fingerprints = new Set<string>();

  records.forEach((record, index) => {
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new Error(`Bản ghi ${index + 1} không phải object hợp lệ.`);
    }

    const id = typeof record.id === 'string' ? record.id.trim() : '';
    const title = typeof record.title === 'string' ? record.title.trim() :
      (typeof record.question === 'string' ? record.question.trim() : '');
    const content = typeof record.content === 'string' ? record.content.trim() :
      (typeof record.answer === 'string' ? record.answer.trim() : '');

    const maxRawIdLength = packId ? 159 - packId.length : 160;
    if (!id || id.length > maxRawIdLength || ids.has(id)) {
      throw new Error(`ID bản ghi ${index + 1} bị thiếu, quá dài hoặc trùng: "${id}".`);
    }
    if (!title || !content) {
      throw new Error(`Bản ghi "${id}" cần title/question và content/answer.`);
    }
    if (record.status !== 'published') {
      throw new Error(`Bản ghi "${id}" chưa có trạng thái published sau kiểm duyệt.`);
    }
    if (typeof record.trustLevel !== 'string' || !['curated', 'source_verified'].includes(record.trustLevel)) {
      throw new Error(`Bản ghi "${id}" cần trustLevel curated hoặc source_verified.`);
    }

    const provenance = record.provenance as UnknownRecord | null | undefined;
    if (
      !provenance ||
      typeof provenance !== 'object' ||
      typeof provenance.type !== 'string' ||
      !PACK_PROVENANCE_TYPES.has(provenance.type) ||
      typeof provenance.reference !== 'string' ||
      !provenance.reference.trim() ||
      typeof provenance.license !== 'string' ||
      !provenance.license.trim()
    ) {
      throw new Error(`Bản ghi "${id}" thiếu nguồn gốc hoặc thông tin giấy phép hợp lệ.`);
    }

    const fingerprint = sha256HexSync(`${normalizeText(title)}\n${normalizeText(content)}`);
    if (fingerprints.has(fingerprint)) {
      throw new Error(`Bản ghi "${id}" trùng nội dung chuẩn hóa với một bản ghi khác.`);
    }

    ids.add(id);
    fingerprints.add(fingerprint);
  });

  return records;
}

export function buildKnowledgePack<TRecord extends UnknownRecord>(
  records: readonly TRecord[],
  {
    packId,
    locale = 'vi',
    categoryId,
    version = '1.0.0',
  }: BuildKnowledgePackOptions = {},
): {
  manifest: KnowledgePackManifest & { schemaVersion: number; version: string; fileName: string };
  jsonl: string;
} {
  if (typeof packId !== 'string' || !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(packId)) {
    throw new Error('packId không hợp lệ.');
  }
  if (typeof locale !== 'string' || !locale.trim()) throw new Error('locale không hợp lệ.');
  if (typeof categoryId !== 'string' || !categoryId.trim()) throw new Error('categoryId không hợp lệ.');

  validatePackRecords(records, packId);
  const jsonl = `${records.map((record) => JSON.stringify({
    ...record,
    locale: record.locale || locale,
    categoryId: record.categoryId || categoryId,
  })).join('\n')}\n`;
  const sha256 = sha256HexSync(jsonl);

  const manifest = {
    schemaVersion: KNOWLEDGE_PACK_SCHEMA_VERSION,
    packId,
    version,
    locale,
    categoryId,
    format: 'jsonl',
    recordCount: records.length,
    fileName: `${packId}.jsonl`,
    sha256,
  };

  return { manifest, jsonl };
}

function validateManifest(manifest: unknown): asserts manifest is KnowledgePackManifest {
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new Error('Manifest gói kiến thức không hợp lệ.');
  }
  const record = manifest as UnknownRecord;
  if (record.schemaVersion !== KNOWLEDGE_PACK_SCHEMA_VERSION) {
    throw new Error('Phiên bản schema của gói kiến thức không được hỗ trợ.');
  }
  if (typeof record.packId !== 'string' ||
    !/^[a-z0-9][a-z0-9._-]{1,100}$/i.test(record.packId)) {
    throw new Error('Manifest thiếu packId hợp lệ.');
  }
  if (!Number.isInteger(record.recordCount) ||
    (record.recordCount as number) < 1 ||
    (record.recordCount as number) > MAX_KNOWLEDGE_PACK_RECORDS) {
    throw new Error(`Số bản ghi trong gói phải từ 1 đến ${MAX_KNOWLEDGE_PACK_RECORDS}.`);
  }
  if (record.format !== 'jsonl') {
    throw new Error('Định dạng gói hiện chỉ hỗ trợ JSONL.');
  }
  if (typeof record.sha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(record.sha256)) {
    throw new Error('Manifest cần checksum SHA-256 hợp lệ.');
  }
  if (typeof record.locale !== 'string' || !record.locale.trim()) {
    throw new Error('Manifest cần khai báo locale.');
  }
  if (typeof record.categoryId !== 'string' || !record.categoryId.trim()) {
    throw new Error('Manifest cần khai báo categoryId.');
  }
}


export function parseKnowledgePackJsonl(text: string, manifest: KnowledgePackManifest) {
  validateManifest(manifest);
  if (typeof text !== 'string') throw new TypeError('Nội dung gói phải là văn bản.');

  const records: UnknownRecord[] = [];
  const ids = new Set<string>();
  const fingerprints = new Set<string>();
  const lines = text.split(/\r?\n/);
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index].trim();
    if (!line) continue;
    let record: unknown;
    try {
      record = JSON.parse(line);
    } catch {
      throw new Error(`Dòng JSONL số ${index + 1} không hợp lệ.`);
    }
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      throw new Error(`Dòng JSONL số ${index + 1} phải là một object.`);
    }
    const recordData = record as UnknownRecord;
    const id = typeof recordData.id === 'string' ? recordData.id.trim() : '';
    const title = typeof recordData.title === 'string' ? recordData.title.trim() :
      (typeof recordData.question === 'string' ? recordData.question.trim() : '');
    const content = typeof recordData.content === 'string' ? recordData.content.trim() :
      (typeof recordData.answer === 'string' ? recordData.answer.trim() : '');
    const maxRawIdLength = 159 - manifest.packId.length;
    if (!id || id.length > maxRawIdLength || ids.has(id) || !title || !content) {
      throw new Error(`Bản ghi dòng ${index + 1} thiếu ID/tiêu đề/nội dung hoặc có ID trùng.`);
    }

    const fingerprint = `${normalizeText(title)}\n${normalizeText(content)}`;
    if (fingerprints.has(fingerprint)) {
      throw new Error(`Bản ghi dòng ${index + 1} trùng nội dung đã chuẩn hóa.`);
    }

    const provenance = recordData.provenance as UnknownRecord | null | undefined;
    const validProvenance = provenance && typeof provenance === 'object' &&
      ['official', 'publication', 'documentation', 'authored', 'expert_review'].includes(provenance.type as string) &&
      typeof provenance.reference === 'string' && provenance.reference.trim() &&
      typeof provenance.license === 'string' && provenance.license.trim();
    if (!validProvenance) {
      throw new Error(`Bản ghi dòng ${index + 1} thiếu nguồn gốc hoặc giấy phép hợp lệ.`);
    }
    if (recordData.status !== 'published' ||
      !['curated', 'source_verified'].includes(recordData.trustLevel as string)) {
      throw new Error(`Bản ghi dòng ${index + 1} chưa được kiểm duyệt hoặc xác minh.`);
    }

    ids.add(id);
    fingerprints.add(fingerprint);
    records.push({
      ...recordData,
      locale: recordData.locale || manifest.locale,
      categoryId: recordData.categoryId || manifest.categoryId,
    });
    if (records.length > manifest.recordCount) {
      throw new Error('Gói chứa nhiều bản ghi hơn manifest đã khai báo.');
    }
  }

  if (records.length !== manifest.recordCount) {
    throw new Error(`Manifest khai báo ${manifest.recordCount} bản ghi nhưng tệp có ${records.length}.`);
  }
  return records;
}

export async function installKnowledgePack({ manifest, file }: { manifest: unknown; file: KnowledgePackFileLike }) {
  validateManifest(manifest);
  if (!file || typeof file.arrayBuffer !== 'function' || !Number.isFinite(file.size)) {
    throw new TypeError('Cần chọn tệp gói kiến thức hợp lệ.');
  }
  if (file.size <= 0) {
    throw new Error('Tệp gói kiến thức rỗng hoặc không có dữ liệu.');
  }
  if (file.size > MAX_KNOWLEDGE_PACK_BYTES) {
    throw new Error(`Gói vượt giới hạn ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MiB.`);
  }

  const buffer = await file.arrayBuffer();
  const actualChecksum = await sha256Hex(buffer);
  if (actualChecksum.toLowerCase() !== manifest.sha256.toLowerCase()) {
    throw new Error('Checksum SHA-256 không khớp. Gói có thể đã hỏng hoặc bị thay đổi.');
  }

  let text;
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(buffer);
  } catch {
    throw new Error('Tệp JSONL không phải UTF-8 hợp lệ.');
  }
  const records = parseKnowledgePackJsonl(text, manifest);
  const result = await replaceKnowledgePack(manifest.packId, records);
  // [SQLITE] Persist the linear Flat Binary Buffer so the search runtime can
  // hydrate Top-K hits without re-reading JSONL. Failure is non-fatal: the
  // buffer stays rebuildable from SQLite at any time.
  try {
    const flatBuffer = buildFlatKnowledgeBuffer(records);
    await persistFlatKnowledgeBuffer(manifest.packId, flatBuffer);
  } catch {
    // Flat buffer cache is best-effort (incognito/Node have no durable storage).
  }
  return {
    ...result,
    checksum: actualChecksum,
    locale: manifest.locale,
    categoryId: manifest.categoryId,
    version: typeof manifest.version === 'string' ? manifest.version : '1',
  };
}

// ---------------------------------------------------------------------------
// Flat Binary Buffer: one linear ArrayBuffer holding every record's
// id/question/answer as length-prefixed UTF-8 payload plus a Uint32 offset
// table, so the runtime can hydrate Top-K hits with O(1) random access and no
// per-record JS objects until decode time.
// ---------------------------------------------------------------------------

export const FLAT_KNOWLEDGE_BUFFER_MAGIC = 0x44454d46; // 'DEMF'
export const FLAT_KNOWLEDGE_BUFFER_VERSION = 1;
const FLAT_KNOWLEDGE_HEADER_BYTES = 16;
const FLAT_KNOWLEDGE_ENTRY_U32 = 6; // idOff,idLen,qOff,qLen,aOff,aLen

interface FlatPackRecordEntry {
  id: string;
  question: string;
  answer: string;
}

function flatKnowledgeRecordParts(record: UnknownRecord): FlatPackRecordEntry {
  const id = typeof record.id === 'string' ? record.id : '';
  const question = typeof record.question === 'string' && record.question.trim()
    ? record.question
    : (typeof record.title === 'string' ? record.title : '');
  const answer = typeof record.answer === 'string' && record.answer.trim()
    ? record.answer
    : (typeof record.content === 'string' ? record.content : '');
  if (!id || !question || !answer) {
    throw new Error(`Bản ghi phẳng thiếu id/question/answer: "${id}".`);
  }
  return { id, question, answer };
}

/**
 * Serializes records into a single linear ArrayBuffer:
 *   [u32 magic][u32 version][u32 recordCount][u32 flags]
 *   [recordCount × 6 u32 offset table]
 *   [UTF-8 payload: id bytes, question bytes, answer bytes per record]
 */
export function buildFlatKnowledgeBuffer(records: readonly UnknownRecord[]): ArrayBuffer {
  if (!Array.isArray(records) || records.length === 0) {
    throw new Error('Flat knowledge buffer cần ít nhất một bản ghi.');
  }
  const encoder = new TextEncoder();
  const parts = records.map(flatKnowledgeRecordParts);
  const encoded = parts.map((part) => ({
    id: encoder.encode(part.id),
    question: encoder.encode(part.question),
    answer: encoder.encode(part.answer),
  }));

  let payloadBytes = 0;
  for (const entry of encoded) {
    payloadBytes += entry.id.length + entry.question.length + entry.answer.length;
  }
  const tableBytes = parts.length * FLAT_KNOWLEDGE_ENTRY_U32 * 4;
  const buffer = new ArrayBuffer(FLAT_KNOWLEDGE_HEADER_BYTES + tableBytes + payloadBytes);
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  view.setUint32(0, FLAT_KNOWLEDGE_BUFFER_MAGIC, true);
  view.setUint32(4, FLAT_KNOWLEDGE_BUFFER_VERSION, true);
  view.setUint32(8, parts.length, true);
  view.setUint32(12, 0, true);

  let cursor = FLAT_KNOWLEDGE_HEADER_BYTES + tableBytes;
  for (let index = 0; index < encoded.length; index += 1) {
    const entry = encoded[index];
    const tableOffset = FLAT_KNOWLEDGE_HEADER_BYTES + index * FLAT_KNOWLEDGE_ENTRY_U32 * 4;
    const idOffset = cursor;
    bytes.set(entry.id, cursor);
    cursor += entry.id.length;
    const questionOffset = cursor;
    bytes.set(entry.question, cursor);
    cursor += entry.question.length;
    const answerOffset = cursor;
    bytes.set(entry.answer, cursor);
    cursor += entry.answer.length;
    view.setUint32(tableOffset + 0, idOffset, true);
    view.setUint32(tableOffset + 4, entry.id.length, true);
    view.setUint32(tableOffset + 8, questionOffset, true);
    view.setUint32(tableOffset + 12, entry.question.length, true);
    view.setUint32(tableOffset + 16, answerOffset, true);
    view.setUint32(tableOffset + 20, entry.answer.length, true);
  }
  return buffer;
}

/** O(1) random-access reader over a Flat Binary Buffer payload. */
export class FlatKnowledgeBufferReader {
  private readonly view: DataView;
  private readonly data: Uint8Array;
  private readonly decoder = new TextDecoder('utf-8');
  private readonly source: ArrayBuffer;
  private idIndex: Map<string, number> | null = null;

  constructor(buffer: ArrayBuffer) {
    this.source = buffer;
    this.view = new DataView(buffer);
    this.data = new Uint8Array(buffer);
    if (buffer.byteLength < FLAT_KNOWLEDGE_HEADER_BYTES ||
      this.view.getUint32(0, true) !== FLAT_KNOWLEDGE_BUFFER_MAGIC ||
      this.view.getUint32(4, true) !== FLAT_KNOWLEDGE_BUFFER_VERSION) {
      throw new Error('Flat knowledge buffer có header không hợp lệ.');
    }
    const recordCount = this.view.getUint32(8, true);
    const required = FLAT_KNOWLEDGE_HEADER_BYTES + recordCount * FLAT_KNOWLEDGE_ENTRY_U32 * 4;
    if (!Number.isInteger(recordCount) || recordCount < 1 || buffer.byteLength < required) {
      throw new Error('Flat knowledge buffer bị cắt ngắn hoặc sai số bản ghi.');
    }
  }

  get recordCount(): number {
    return this.view.getUint32(8, true);
  }

  /** Raw buffer for zero-copy transfer to workers / persistent cache. */
  get arrayBuffer(): ArrayBuffer {
    return this.source;
  }

  private entryOffset(index: number): number {
    return FLAT_KNOWLEDGE_HEADER_BYTES + index * FLAT_KNOWLEDGE_ENTRY_U32 * 4;
  }

  private decodeField(offset: number, length: number): string {
    return this.decoder.decode(this.data.subarray(offset, offset + length));
  }

  /** Decodes exactly one record — strings are only materialized for hits. */
  get(index: number): FlatPackRecordEntry {
    if (!Number.isInteger(index) || index < 0 || index >= this.recordCount) {
      throw new RangeError('Flat knowledge buffer index ngoài phạm vi.');
    }
    const base = this.entryOffset(index);
    return {
      id: this.decodeField(this.view.getUint32(base, true), this.view.getUint32(base + 4, true)),
      question: this.decodeField(this.view.getUint32(base + 8, true), this.view.getUint32(base + 12, true)),
      answer: this.decodeField(this.view.getUint32(base + 16, true), this.view.getUint32(base + 20, true)),
    };
  }

  /**
   * O(1) lookup by record id. The id→slot map is built lazily on first use so
   * sequential Top-K hydration never pays the O(n) scan.
   */
  getById(id: string): FlatPackRecordEntry | null {
    if (typeof id !== 'string' || !id) return null;
    if (!this.idIndex) {
      const map = new Map<string, number>();
      for (let index = 0; index < this.recordCount; index += 1) {
        const base = this.entryOffset(index);
        map.set(
          this.decodeField(this.view.getUint32(base, true), this.view.getUint32(base + 4, true)),
          index,
        );
      }
      this.idIndex = map;
    }
    const slot = this.idIndex.get(id);
    return slot === undefined ? null : this.get(slot);
  }
}

// ---------------------------------------------------------------------------
// Durable flat-pack cache: Cache Storage first, OPFS file fallback. Every
// operation is wrapped so incognito/private modes degrade to RAM-only.
// ---------------------------------------------------------------------------

const FLAT_PACK_CACHE_NAME = 'demi-flat-knowledge-packs';
const FLAT_PACK_OPFS_DIRECTORY = 'demi-flat-packs';
const FLAT_PACK_NAME_PATTERN = /^[a-z0-9][a-z0-9._-]{0,100}$/i;

interface OpfsFileHandleLike {
  createWritable(): Promise<{ write(data: BufferSource): Promise<void>; close(): Promise<void> }>;
  getFile(): Promise<{ arrayBuffer(): Promise<ArrayBuffer> }>;
}

interface OpfsDirectoryHandleLike {
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<OpfsDirectoryHandleLike>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<OpfsFileHandleLike>;
}

function flatPackStorageAvailable(): boolean {
  return typeof caches !== 'undefined' ||
    (typeof navigator !== 'undefined' &&
      typeof (navigator as { storage?: { getDirectory?: unknown } }).storage?.getDirectory === 'function');
}

async function writeOpfsFlatPack(name: string, buffer: ArrayBuffer): Promise<boolean> {
  const getDirectory = (navigator as { storage?: { getDirectory?: () => Promise<OpfsDirectoryHandleLike> } })
    .storage?.getDirectory;
  if (typeof getDirectory !== 'function') return false;
  try {
    const root = await getDirectory.call((navigator as { storage: { getDirectory: () => Promise<OpfsDirectoryHandleLike> } }).storage);
    const directory = await root.getDirectoryHandle(FLAT_PACK_OPFS_DIRECTORY, { create: true });
    const handle = await directory.getFileHandle(name, { create: true });
    const writable = await handle.createWritable();
    await writable.write(buffer);
    await writable.close();
    return true;
  } catch {
    return false;
  }
}

/**
 * Persists a flat knowledge buffer to Cache Storage (primary) or OPFS (fallback).
 * Returns false silently in environments without durable storage (incognito).
 */
export async function persistFlatKnowledgeBuffer(name: string, buffer: ArrayBuffer): Promise<boolean> {
  if (typeof name !== 'string' || !FLAT_PACK_NAME_PATTERN.test(name) ||
    !(buffer instanceof ArrayBuffer) || buffer.byteLength === 0) {
    return false;
  }
  if (!flatPackStorageAvailable()) return false;
  try {
    if (typeof caches !== 'undefined') {
      const cache = await caches.open(FLAT_PACK_CACHE_NAME);
      await cache.put(`/packs/${name}`, new Response(buffer.slice(0), {
        headers: { 'content-type': 'application/octet-stream' },
      }));
      return true;
    }
  } catch {
    // Cache Storage may be unavailable even when OPFS works; try OPFS next.
  }
  return writeOpfsFlatPack(name, buffer);
}

function resolutionPairKey(question: unknown, answer: unknown) {
  return JSON.stringify([normalizeText(question || ''), normalizeText(answer || '')]);
}

function collectStoreDeletionsFromResolutions(
  resolutions: readonly UnknownRecord[] = [],
  { includePromoted = false, isImport = false }: { includePromoted?: boolean; isImport?: boolean } = {},
) {
  const learnedIdsToDelete = new Set<string>();
  const learnedPairsToDelete = new Set<string>();
  const customIdsToDelete = new Set<string>();
  const bundledIdsToDelete = new Set<string>();
  const replacedRecordIds = new Set<string>();
  const rememberedKeepExisting: UnknownRecord[] = [];

  const queueLearnedDeletion = (question: unknown, id: unknown, answer: unknown) => {
    if (!answer) return;
    if (id) {
      learnedIdsToDelete.add(JSON.stringify([id, normalizeText(answer)]));
    }
    learnedPairsToDelete.add(resolutionPairKey(question, answer));
  };

  for (const item of resolutions) {
    if (!item || item.action === 'skip') continue;
    const shouldRemovePromoted = includePromoted &&
      (item.action === 'replace' || item.action === 'keep_separate');
    const shouldRemoveByUser = Boolean(item.deleteOld);

    if (item.action === 'replace' && (shouldRemovePromoted || shouldRemoveByUser)) {
      queueLearnedDeletion(item.question, item.learnedId, item.selectedAnswer);
      if (shouldRemoveByUser) {
        if (item.previousAnswer) {
          learnedPairsToDelete.add(resolutionPairKey(item.question, item.previousAnswer));
          if (item.previousQuestion) {
            learnedPairsToDelete.add(resolutionPairKey(item.previousQuestion, item.previousAnswer));
          }
          if (item.recordId) {
            learnedIdsToDelete.add(JSON.stringify([item.recordId, normalizeText(item.previousAnswer)]));
          }
          if (item.learnedId) {
            learnedIdsToDelete.add(JSON.stringify([item.learnedId, normalizeText(item.previousAnswer)]));
          }
        }
        if (item.recordId) {
          bundledIdsToDelete.add(item.recordId as string);
          replacedRecordIds.add(item.recordId as string);
        }
        if (item.learnedId && item.learnedId !== item.recordId) {
          customIdsToDelete.add(item.learnedId as string);
        }
        if (!isImport && item.recordId) {
          customIdsToDelete.add(item.recordId as string);
        }
      }
    } else if (item.action === 'keep_separate') {
      if (shouldRemovePromoted || shouldRemoveByUser) {
        queueLearnedDeletion(item.question, item.learnedId, item.selectedAnswer);
      }
      if (shouldRemoveByUser && item.deletedRecordId) {
        customIdsToDelete.add(item.deletedRecordId as string);
        bundledIdsToDelete.add(item.deletedRecordId as string);
        queueLearnedDeletion(item.question, item.deletedRecordId, item.previousAnswer);
      }
    } else if (item.action === 'keep_existing') {
      if (shouldRemoveByUser) {
        queueLearnedDeletion(item.question, item.learnedId, item.previousAnswer);
      } else if (item.previousAnswer && item.selectedAnswer) {
        rememberedKeepExisting.push({
          recordId: item.recordId,
          question: item.question,
          learnedAnswer: item.previousAnswer,
          existingAnswer: item.selectedAnswer,
        });
      }
    }
  }

  return {
    learnedIdsToDelete,
    learnedPairsToDelete,
    customIdsToDelete,
    bundledIdsToDelete,
    replacedRecordIds,
    rememberedKeepExisting,
  };
}

function filterRemainingLearnedEntries(
  entries: GenerationKnowledgeRecord[],
  { learnedIdsToDelete, learnedPairsToDelete }: { learnedIdsToDelete: Set<string>; learnedPairsToDelete: Set<string> },
) {
  if (!learnedIdsToDelete.size && !learnedPairsToDelete.size) return entries;
  return entries.filter((entry) => {
    const normalizedAnswer = normalizeText(entry.answer || '');
    const idKey = entry.id ? JSON.stringify([entry.id, normalizedAnswer]) : '';
    const pairKey = resolutionPairKey(entry.question || '', entry.answer || '');
    return !(idKey && learnedIdsToDelete.has(idKey)) && !learnedPairsToDelete.has(pairKey);
  });
}

async function loadRememberedKeepExisting(): Promise<UnknownRecord[]> {
  try {
    const stored = await getKnowledgeMetadata(EXPORT_RESOLUTIONS_METADATA_KEY);
    const keepExisting = (stored as UnknownRecord | null | undefined)?.keepExisting;
    return Array.isArray(keepExisting) ? keepExisting as UnknownRecord[] : [];
  } catch {
    return [];
  }
}

async function mergeRememberedKeepExisting(entries: readonly UnknownRecord[]) {
  if (!entries.length) return;
  try {
    const existing = await loadRememberedKeepExisting();
    const byKey = new Map(existing.map((item) => [
      `${item.recordId}::${resolutionPairKey(item.question, item.learnedAnswer)}`,
      item,
    ]));
    for (const item of entries) {
      byKey.set(`${item.recordId}::${resolutionPairKey(item.question, item.learnedAnswer)}`, item);
    }
    await setKnowledgeMetadata(EXPORT_RESOLUTIONS_METADATA_KEY, {
      keepExisting: [...byKey.values()].slice(-500),
      updatedAt: new Date().toISOString(),
    });
  } catch {
    // Metadata persistence is best-effort when running without an initialized DB.
  }
}

/**
 * @param {{
 *   knowledgeData: { qaData: Record<string, unknown>[] },
 *   baseDataSignature?: string,
 *   searchClientRef: { current: Record<string, unknown> | null },
 *   indexReadyRef: { current: boolean },
 *   setIsDataLoading: (loading: boolean) => void,
 *   setExportReview: (review: Record<string, unknown> | null) => void,
 *   setShowLearningManager: (open: boolean) => void,
 *   appendBotReply: (message: string) => void,
 *   refreshLearnedKnowledge?: () => Promise<unknown>,
 *   setExportProgress?: (progress: Record<string, unknown> | null) => void,
 *   setPendingExportConfirm?: (pending: Record<string, unknown> | null) => void,
 * }} options
 */
export function createKnowledgeController({
  knowledgeData,
  searchClientRef,
  indexReadyRef,
  setIsDataLoading,
  setExportReview,
  setShowLearningManager,
  appendBotReply,
  refreshLearnedKnowledge,
  setExportProgress,
  setPendingExportConfirm,
}: KnowledgeControllerOptions) {
  let exportAbortController: AbortController | null = null;
  let lastExportContext: {
    entries: UnknownRecord[];
    report: KnowledgeExportReport & { reviewSessionId?: string };
    reviewSessionId: string;
  } | null = null;
  let reviewSessionSeq = 0;
  let isExportActionBusy = false;
  let isImporting = false;

  const assertValidImportFile = (file: { size?: unknown } | null | undefined, emptyMessage: string, maxBytesMessage: string) => {
    if (!file || typeof file.size !== 'number' || file.size <= 0) {
      throw new Error(emptyMessage);
    }
    if (file.size > MAX_KNOWLEDGE_PACK_BYTES) {
      throw new Error(maxBytesMessage);
    }
  };
  const applyResolutionMutations = async (resolutions: readonly UnknownRecord[], {
    importedEntries = null,
    exportedEntries = null,
    includePromoted = false,
  }: {
    importedEntries?: readonly UnknownRecord[] | null;
    exportedEntries?: readonly UnknownRecord[] | null;
    includePromoted?: boolean;
  } = {}) => {
    const isImport = importedEntries !== null;
    const {
      learnedIdsToDelete,
      learnedPairsToDelete,
      customIdsToDelete,
      bundledIdsToDelete,
      replacedRecordIds,
      rememberedKeepExisting,
    } = collectStoreDeletionsFromResolutions(resolutions, { includePromoted, isImport });

    const [previousCustomEntries, previousLearnedEntries] = await Promise.all([
      getAllCustomKnowledge(),
      getAllLearnedKnowledge(),
    ]);

    let nextCustomEntries: UnknownRecord[];
    if (isImport) {
      const previousCustomById = new Map(previousCustomEntries.map((entry) => [entry.id, entry]));
      nextCustomEntries = [];
      for (const entry of getKnowledgeOverrides(knowledgeData.qaData, importedEntries)) {
        if (customIdsToDelete.has(entry.id)) continue;
        if (
          entry?.verified === true &&
          isSkipConflictResolution(entry.conflictResolution) &&
          previousCustomById.has(entry.id)
        ) {
          nextCustomEntries.push(previousCustomById.get(entry.id) as UnknownRecord);
        } else {
          nextCustomEntries.push(entry);
        }
      }
    } else {
      nextCustomEntries = previousCustomEntries.filter((entry) => !customIdsToDelete.has(entry.id));
    }

    let customReplacedCount = 0;
    if (!isImport && replacedRecordIds.size > 0 && Array.isArray(exportedEntries)) {
      const exportedById = new Map(exportedEntries.map((entry) => [entry.id, entry]));
      const resolutionByRecordId = new Map(
        resolutions
          .filter((item) => item?.action === 'replace' && item.deleteOld && item.recordId)
          .map((item) => [item.recordId, item])
      );
      const upsertedCustom = new Map(nextCustomEntries.map((entry) => [entry.id, entry]));
      for (const recordId of replacedRecordIds) {
        const exportedEntry = exportedById.get(recordId);
        const resolution = resolutionByRecordId.get(recordId);
        if (!exportedEntry) continue;
        upsertedCustom.set(recordId, {
          id: exportedEntry.id,
          question: resolution?.question || getRecordDisplayQuestion(exportedEntry),
          keywords: exportedEntry.keywords || [],
          answer: exportedEntry.answer,
          ...pickRecordVerification(exportedEntry),
        });
        customReplacedCount += 1;
      }
      nextCustomEntries = [...upsertedCustom.values()];
    }

    const resolutionActionByLearnedId = new Map<unknown, unknown>();
    if (!isImport && Array.isArray(resolutions)) {
      for (const item of resolutions) {
        if (item?.learnedId && item.action) {
          resolutionActionByLearnedId.set(item.learnedId, item.action);
        }
      }
    }

    let learnedVerificationUpdated = false;
    const nextLearnedEntries = filterRemainingLearnedEntries(previousLearnedEntries, {
      learnedIdsToDelete,
      learnedPairsToDelete,
    }).map((entry) => {
      const action = entry?.id ? resolutionActionByLearnedId.get(entry.id) : null;
      if (!action) return entry;
      if (entry.verified === true && entry.conflictResolution === action) return entry;
      learnedVerificationUpdated = true;
      return stampVerifiedRecord(entry, action);
    });

    const deletedBundledIds = [...bundledIdsToDelete];
    const previousBundledDeleted = deletedBundledIds.length
      ? await getKnowledgeRecordsByIds(deletedBundledIds, { source: 'bundled' }).catch(() => [])
      : [];

    const customChanged = importedEntries !== null ||
      customReplacedCount > 0 ||
      nextCustomEntries.length !== previousCustomEntries.length;
    const learnedChanged = learnedVerificationUpdated ||
      nextLearnedEntries.length !== previousLearnedEntries.length;

    let customWritten = false;
    let bundledAttempted = false;
    let learnedWritten = false;

    try {
      if (customChanged) {
        await replaceAllCustomKnowledge(nextCustomEntries);
        customWritten = true;
      }
      if (deletedBundledIds.length) {
        bundledAttempted = true;
        for (const deletedId of deletedBundledIds) {
          await deleteKnowledgeRecord(deletedId, { source: 'bundled' });
        }
      }
      if (learnedChanged) {
        await replaceAllLearnedKnowledge(nextLearnedEntries);
        learnedWritten = true;
      }
    } catch (writeError) {
      const rollbackTasks: Promise<unknown>[] = [];
      if (customWritten) {
        rollbackTasks.push(replaceAllCustomKnowledge(previousCustomEntries));
      }
      if (bundledAttempted && previousBundledDeleted.length) {
        rollbackTasks.push(
          putKnowledgeRecords(previousBundledDeleted, { source: 'bundled', conflictPolicy: 'replace' })
        );
      }
      if (learnedWritten) {
        rollbackTasks.push(replaceAllLearnedKnowledge(previousLearnedEntries));
      }
      const rollbackResults = await Promise.allSettled(rollbackTasks);
      const rollbackFailure = rollbackResults.find((result) => result.status === 'rejected');
      if (rollbackFailure) {
        throw new Error(
          `Đồng bộ dữ liệu thất bại và không thể khôi phục hoàn toàn trạng thái trước đó (${formatErrorMessage(rollbackFailure.reason)}). Lỗi gốc: ${formatErrorMessage(writeError)}`,
          { cause: writeError }
        );
      }
      throw writeError;
    }

    await mergeRememberedKeepExisting(rememberedKeepExisting);

    if (learnedChanged || customChanged) {
      await refreshLearnedKnowledge?.();
    }

    return {
      deletedLearnedCount: previousLearnedEntries.length - nextLearnedEntries.length,
      deletedCustomCount: previousCustomEntries.length - nextCustomEntries.length,
    };
  };

  const handleKnowledgeImport = async (event: ImportEventLike) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file || isImporting) {
      input.value = '';
      return;
    }

    isImporting = true;
    reportExportProgress({ stage: 'import-load', processed: 0, total: 3, label: 'Đang đọc tệp JSON kiến thức...' });
    try {
      assertValidImportFile(
        file,
        'Tệp JSON rỗng hoặc không có dữ liệu.',
        `Tệp vượt quá giới hạn ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MiB.`,
      );

      const importText = await file.text();
      const parsedImport = parseKnowledgeFile(importText);
      const importedEntries = parsedImport.qaData;
      reportExportProgress({ stage: 'import-verify', processed: 1, total: 3, label: 'Đang xác minh chữ ký SHA-256 dữ liệu nhập...' });
      const verification = await verifyKnowledgeExportResolution(parsedImport);
      reportExportProgress({ stage: 'import-sync', processed: 2, total: 3, label: `Đang đồng bộ ${formatLocaleCount(importedEntries?.length)} mục vào kho cục bộ...` });
      await applyResolutionMutations(
        verification.verified ? verification.resolutions : [],
        { importedEntries, includePromoted: true }
      );
      appendBotReply(
        `Đã nhập ${importedEntries.length} mục${verification.verified ? ', đã xác minh và khôi phục quyết định xử lý xung đột' : ''} và đồng bộ kho dữ liệu cục bộ; dùng Export Backup để bảo vệ dữ liệu.`
      );
    } catch (error) {
      appendBotReply(`Không nhập được dữ liệu: ${formatErrorMessage(error)}`);
    } finally {
      isImporting = false;
      reportExportProgress(null);
      input.value = '';
    }
  };

  const handleKnowledgePackImport = async (event: ImportEventLike) => {
    const input = event.currentTarget;
    const files = Array.from(input.files || []);
    if (!files.length || isImporting) {
      input.value = '';
      return;
    }

    isImporting = true;
    try {
      const manifestFile = files.find((file) =>
        /(^|\.)manifest\.json$/i.test(file.name || '')
      ) || files.find((file) => (file.name || '').toLowerCase().endsWith('.json'));
      const dataFile = files.find((file) => (file.name || '').toLowerCase().endsWith('.jsonl'));

      if (!manifestFile || !dataFile) {
        throw new Error('Chọn đồng thời tệp manifest.json và tệp dữ liệu .jsonl.');
      }
      assertValidImportFile(
        manifestFile,
        'Tệp manifest.json hoặc dữ liệu .jsonl đang rỗng.',
        `Tổng dung lượng gói vượt ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MiB.`,
      );
      assertValidImportFile(
        dataFile,
        'Tệp manifest.json hoặc dữ liệu .jsonl đang rỗng.',
        `Tổng dung lượng gói vượt ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MiB.`,
      );
      if (manifestFile.size + dataFile.size > MAX_KNOWLEDGE_PACK_BYTES) {
        throw new Error(`Tổng dung lượng gói vượt ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MiB.`);
      }

      setIsDataLoading(true);
      reportExportProgress({ stage: 'pack-verify', processed: 0, total: 2, label: 'Đang kiểm tra manifest và checksum gói kiến thức...' });
      const manifestText = await manifestFile.text();
      if (!manifestText.trim()) {
        throw new Error('Tệp manifest.json rỗng.');
      }
      const manifest = JSON.parse(manifestText) as unknown;
      if (!indexReadyRef.current || !searchClientRef.current) {
        throw new Error('Kho tìm kiếm cục bộ chưa sẵn sàng. Hãy tải lại ứng dụng trước khi cài gói.');
      }
      reportExportProgress({ stage: 'pack-install', processed: 1, total: 2, label: `Đang cài gói "${(manifest as { packId?: unknown })?.packId || 'kiến thức'}" vào kho kiến thức...` });
      const packClient = searchClientRef.current as KnowledgeSearchClientLike;
      const result = (await packClient.installPack?.(manifest, dataFile)) as UnknownRecord | null | undefined;
      appendBotReply(
        `Đã cài gói kiến thức "${result?.packId || ''}" với ${formatLocaleCount(result?.written as number)} bản ghi. Gói được lưu cục bộ và có thể tìm kiếm ngay trên thiết bị.`
      );
    } catch (error) {
      appendBotReply(
        `Không cài được gói kiến thức: ${formatErrorMessage(error)}`
      );
    } finally {
      isImporting = false;
      reportExportProgress(null);
      setIsDataLoading(false);
      input.value = '';
    }
  };

  const getExportEntries = async () => {
    const [learnedEntries, customEntries, rememberedKeepExisting] = await Promise.all([
      getAllLearnedKnowledge(),
      getAllCustomKnowledge(),
      loadRememberedKeepExisting(),
    ]);
    const baseAnswerById = new Map(
      ((knowledgeData.qaData as UnknownRecord[] | undefined) || []).map((item) => [item.id, item.answer])
    );
    const rememberedPairs = new Set(
      rememberedKeepExisting
        .filter((item) => baseAnswerById.get(item.recordId) === item.existingAnswer)
        .map((item) => resolutionPairKey(item.question, item.learnedAnswer))
    );
    const entriesById = new Map<unknown, UnknownRecord>();
    for (const item of learnedEntries) {
      if (rememberedPairs.has(resolutionPairKey(item.question, item.answer))) continue;
      entriesById.set(item.id, item);
    }
    customEntries.forEach((item) => {
      entriesById.set(item.id, {
        id: item.id,
        question: getRecordDisplayQuestion(item),
        keywords: item.keywords || [],
        answer: item.answer,
        ...pickRecordVerification(item),
      });
    });
    return [...entriesById.values()];
  };

  const confirmAndDownloadExport = async (data: unknown, confirmMessage: string) => {
    if (!window.confirm(confirmMessage)) return false;
    await downloadJsonFileAsync(data, 'demi-knowledge.json');
    return true;
  };

  const formatExportProgressLabel = (progress: ExportProgressInfo | null | undefined) => {
    const total = Number(progress?.total) || 0;
    const processed = Number(progress?.processed) || 0;
    if (progress?.stage === 'sign') return 'Đang tạo mã kiểm tra toàn vẹn SHA-256...';
    if (progress?.stage === 'resolve') return 'Đang áp dụng lựa chọn xử lý xung đột...';
    if (progress?.stage === 'sync') return 'Đang đồng bộ kho kiến thức cục bộ...';
    if (progress?.stage === 'load' || !total) return 'Đang chuẩn bị dữ liệu xuất...';
    return `Đang kiểm tra trùng lặp (${formatLocaleCount(processed)}/${formatLocaleCount(total)} câu)...`;
  };

  const reportExportProgress = (progress: ExportProgressInfo | null) => {
    setExportProgress?.(
      progress
        ? {
            active: true,
            stage: progress.stage || 'scan',
            processed: Number(progress.processed) || 0,
            total: Number(progress.total) || 0,
            label: progress.label || formatExportProgressLabel(progress),
          }
        : null,
    );
  };

  const isReusableExportContext = (entries: readonly UnknownRecord[]) => {
    const context = lastExportContext;
    return Boolean(
    context &&
    Array.isArray(context.entries) &&
    context.entries.length === entries.length &&
    entries.every((entry, idx) => {
      const prev = context.entries[idx];
      return prev &&
        prev.id === entry.id &&
        prev.question === entry.question &&
        prev.answer === entry.answer &&
        Boolean(prev.verified) === Boolean(entry.verified) &&
        (prev.conflictResolution ?? null) === (entry.conflictResolution ?? null);
    }),
    );
  };

  const cancelExport = () => {
    if (exportAbortController) {
      exportAbortController.abort();
      exportAbortController = null;
    }
    reportExportProgress(null);
  };

  const runWorkerExportTask = async <T>(
    workerMethod: string,
    payload: unknown,
    localFallback: () => Promise<T>,
    signal: AbortSignal,
  ): Promise<T> => {
    const client = searchClientRef?.current as KnowledgeSearchClientLike | null | undefined;
    if (client && typeof client[workerMethod] === 'function') {
      try {
        return await client[workerMethod](payload, reportExportProgress, { signal });
      } catch (error) {
        if ((error as { name?: unknown } | null)?.name === 'AbortError') throw error;
        // Fall back to chunked async execution on environments without Worker support.
      }
    }
    return localFallback();
  };

  const runPrepareExport = (entries: readonly UnknownRecord[], signal: AbortSignal) => runWorkerExportTask<ExportTaskResult>(
    'prepareExportReport',
    { baseData: knowledgeData, entries },
    () => prepareVerifiedExportReport(knowledgeData, entries, {
      chunkSize: 40,
      yieldBetweenChunks: true,
      signal,
      onProgress: reportExportProgress,
    }),
    signal,
  );

  const runResolveExport = (entries: readonly UnknownRecord[], choices: unknown, precomputedReport: KnowledgeExportReport | null, signal: AbortSignal) => runWorkerExportTask<ExportTaskResult>(
    'resolveExportReport',
    { baseData: knowledgeData, entries, choices, precomputedReport },
    () => resolveVerifiedExportReport(
      knowledgeData,
      entries,
      choices,
      precomputedReport,
      reportExportProgress,
    ),
    signal,
  );

  const finalizeExportDownload = async (verifiedData: VerifiedExportData, replyMessage: string) => {
    reportExportProgress({ stage: 'sync', processed: 0, total: 0 });
    await applyResolutionMutations(
      (verifiedData.demiResolution?.resolutions as UnknownRecord[] | undefined) || [],
      {
        includePromoted: false,
        exportedEntries: verifiedData.qaData as UnknownRecord[] | undefined,
      },
    );
    lastExportContext = null;
    setExportReview(null);
    setPendingExportConfirm?.(null);
    setShowLearningManager(false);
    appendBotReply(replyMessage);
  };

  const exportKnowledge = async () => {
    exportAbortController?.abort();
    const controller = new AbortController();
    exportAbortController = controller;
    setPendingExportConfirm?.(null);
    reportExportProgress({ stage: 'load', processed: 0, total: 0 });
    try {
      const entries = await getExportEntries();
      if (controller.signal.aborted) return false;
      const { report, verifiedData } = await runPrepareExport(entries, controller.signal);
      if (controller.signal.aborted) return false;

      if (report.conflicts.length > 0) {
        const reviewSessionId = `review-${++reviewSessionSeq}`;
        const reviewWithSession = { ...report, reviewSessionId };
        lastExportContext = { entries, report: reviewWithSession, reviewSessionId };
        setExportReview(reviewWithSession);
        setShowLearningManager(true);
        appendBotReply(
          `Đối soát trước khi xuất: ${formatLocaleCount(report.stats.added)} bản ghi mới sẵn sàng xuất thẳng; ${formatLocaleCount(report.conflicts.length)} bản ghi nghi ngờ trùng lặp đang chờ duyệt (không có dữ liệu nào bị xóa mất).`,
        );
        return false;
      }

      lastExportContext = null;
      const finalData = verifiedData || await createVerifiedKnowledgeExport(
        report.data,
        report.resolutions,
        buildExportVerificationOptions(knowledgeData, entries),
      );

      if (setPendingExportConfirm) {
        setPendingExportConfirm({
          verifiedData: finalData,
          stats: report.stats,
          deletedCount: ((finalData.demiResolution?.resolutions as UnknownRecord[] | undefined) || []).filter((item) => item.deleteOld).length,
        });
        setShowLearningManager(true);
        return false;
      }

      const {
        original,
        learned,
        added,
        duplicates,
        conflicts,
        total,
      } = report.stats;
      if (!await confirmAndDownloadExport(
        finalData,
        `Thống kê Export\n- Xuất thẳng: ${added} bản ghi mới · Chờ duyệt: ${conflicts} bản ghi nghi ngờ trùng lặp\n- Bản ghi gốc: ${original}\n- Bản ghi đã học: ${learned}\n- Bản ghi trùng đã xử lý: ${duplicates}\n- Tổng sau hợp nhất: ${total}\n\nBạn muốn tiếp tục tải JSON?`
      )) return false;

      await applyResolutionMutations(
        (finalData.demiResolution?.resolutions as UnknownRecord[] | undefined) || [],
        {
          includePromoted: false,
          exportedEntries: finalData.qaData as UnknownRecord[] | undefined,
        },
      );
      return true;
    } catch (error) {
      if ((error as { name?: unknown } | null)?.name === 'AbortError') return false;
      throw error;
    } finally {
      if (exportAbortController === controller) {
        exportAbortController = null;
        reportExportProgress(null);
      }
    }
  };

  const confirmPendingExportDownload = async (pending: PendingExportConfirm | null) => {
    if (!pending?.verifiedData || isExportActionBusy) return false;
    isExportActionBusy = true;
    reportExportProgress({ stage: 'sync', processed: 0, total: 0 });
    try {
      await downloadJsonFileAsync(pending.verifiedData, 'demi-knowledge.json');
      const stats = (pending.stats || {}) as Record<string, unknown>;
      const added = Number(stats.added) || 0;
      const pendingConflicts = Number(stats.conflicts) || 0;
      const total = Number(stats.total) || 0;
      await finalizeExportDownload(
        pending.verifiedData,
        `Xuất thành công ${formatLocaleCount(added)} bản ghi mới (tổng ${formatLocaleCount(total)} bản ghi sau hợp nhất; ${formatLocaleCount(pendingConflicts)} bản ghi nghi ngờ trùng lặp đang chờ duyệt). Hãy kiểm tra nội dung trước khi cập nhật dự án.`,
      );
      return true;
    } catch (error) {
      appendBotReply(`Không xuất được dữ liệu: ${formatErrorMessage(error)}`);
      return false;
    } finally {
      isExportActionBusy = false;
      reportExportProgress(null);
    }
  };

  const cancelPendingExportConfirm = () => {
    setPendingExportConfirm?.(null);
  };

  const resolveExport = async (choices: unknown) => {
    if (isExportActionBusy) return;
    isExportActionBusy = true;
    exportAbortController?.abort();
    const controller = new AbortController();
    exportAbortController = controller;
    reportExportProgress({ stage: 'resolve', processed: 0, total: 0 });
    try {
      const entries = await getExportEntries();
      if (controller.signal.aborted) return;
      const precomputedReport = isReusableExportContext(entries) ? lastExportContext?.report ?? null : null;
      const { report, verifiedData } = await runResolveExport(
        entries,
        choices,
        precomputedReport,
        controller.signal,
      );
      if (controller.signal.aborted) return;

      if (report.conflicts.length > 0) {
        const reviewSessionId = lastExportContext?.reviewSessionId || `review-${++reviewSessionSeq}`;
        setExportReview({
          ...report,
          reviewSessionId,
          validationError: `Vui lòng chọn cách xử lý cho tất cả ${formatLocaleCount(report.conflicts.length)} mục nghi ngờ trùng lặp trước khi tiếp tục.`,
        });
        return;
      }

      const { original, learned, added, duplicates, skipped, total } = report.stats;
      const deletedCount = report.resolutions.filter((item) => item.deleteOld).length;
      const finalData = verifiedData || await createVerifiedKnowledgeExport(
        report.data,
        report.resolutions,
        buildExportVerificationOptions(knowledgeData, entries),
      );

      if (setPendingExportConfirm) {
        await downloadJsonFileAsync(finalData, 'demi-knowledge.json');
      } else if (!await confirmAndDownloadExport(
        finalData,
        `Đã xử lý xung đột.\nBản ghi gốc: ${original} · Đã học: ${learned} · Mới: ${added} · Trùng: ${duplicates} · Bỏ qua: ${skipped} · Xóa cũ: ${deletedCount} · Tổng: ${total}\nTải demi-knowledge.json?`
      )) {
        return;
      }

      await finalizeExportDownload(
        finalData,
        deletedCount > 0
          ? `Xuất thành công ${formatLocaleCount(added)} bản ghi mới (tổng ${formatLocaleCount(total)} bản ghi) và đồng bộ xóa ${formatLocaleCount(deletedCount)} bản ghi/câu hỏi cũ theo quyết định của bạn.`
          : `Xuất thành công ${formatLocaleCount(added)} bản ghi mới (tổng ${formatLocaleCount(total)} bản ghi; 0 bản ghi nghi ngờ trùng lặp đang chờ duyệt). Hãy kiểm tra nội dung trước khi cập nhật dự án.`,
      );
    } catch (error) {
      if ((error as { name?: unknown } | null)?.name === 'AbortError') return;
      appendBotReply(`Không xuất được dữ liệu: ${formatErrorMessage(error)}`);
    } finally {
      isExportActionBusy = false;
      if (exportAbortController === controller) {
        exportAbortController = null;
        reportExportProgress(null);
      }
    }
  };

  const handleExportButtonClick = async () => {
    try {
      if (await exportKnowledge()) {
        appendBotReply(
          'Đã xuất kho kiến thức Demi. Hãy kiểm tra nội dung trước khi cập nhật dự án.'
        );
      }
    } catch (error) {
      appendBotReply(`Không xuất được dữ liệu: ${formatErrorMessage(error)}`);
    }
  };

  return {
    handleKnowledgeImport,
    handleKnowledgePackImport,
    handleExportButtonClick,
    exportKnowledge,
    resolveExport,
    cancelExport,
    confirmPendingExportDownload,
    cancelPendingExportConfirm,
  };
}


// === Section 2: Chat Runtime, Hooks & Command Orchestration ===
let messageIdSequence = 0;

export const TIER1_DIRECT_THRESHOLD = 0.85;
export const TIER2_LLM_THRESHOLD = 0.55;
export const TIER3_INSUFFICIENT_DATA_MESSAGE =
  'Chưa tìm thấy dữ liệu chính xác cho câu hỏi này trong kho tri thức. Bạn có thể bấm "Dạy bot câu này" hoặc dùng lệnh /learn [câu hỏi] | [câu trả lời] để bổ sung kiến thức mới.';
export const LLM_LOCAL_FALLBACK_NOTE =
  'Lưu ý: Câu trả lời từ mô hình AI cục bộ (Gemma 3 270M), không nằm trong kho tri thức.';

interface WasmChatEngine {
  isSocialGreetingOrFiller?: (text: string) => boolean;
  expandConversationalQuery?: (
    currentQuery: string,
    messagesJson: string,
    excludeIdsJson: string,
  ) => string;
  evaluateAnswerTier?: (inputJson: string) => string;
}

let wasmChatEngine: WasmChatEngine | null = null;

export function installWasmChatEngine(engine: WasmChatEngine | null): void {
  wasmChatEngine = engine;
}

export type ChatAnswerResult = ReturnType<typeof findBestAnswer> & {
  questionCoverage?: number;
  vectorScore?: number;
  lexicalScore?: number;
  bm25Raw?: number;
  matchedIdentifiers?: string[];
};
type ChatContextEntry = GenerationKnowledgeRecord;
export type ChatCitation = {
  id?: string;
  question: string;
  answer?: string;
  source?: string;
  categoryId?: string;
  score?: unknown;
};

type LLMGenerateResult = {
  workerReset?: boolean;
  device?: string | null;
  dtype?: string | null;
  [key: string]: unknown;
};

export interface ChatMessage {
  id?: string;
  sender?: string;
  role?: string;
  text?: string;
  content?: string;
  time?: string;
  isStreaming?: boolean;
  isTyping?: boolean;
  aiMode?: string;
  citations?: ChatCitation[];
  tokensPerSec?: unknown;
  tokenCount?: unknown;
  knowledgeSource?: string;
  knowledgeOrigin?: string;
  unknownQuestion?: string;
  llmFallback?: boolean;
  llmFallbackNote?: string;
  [key: string]: unknown;
}

type SearchClientLike = ReturnType<typeof createKnowledgeSearchClient>;
type LLMClientLike = ReturnType<typeof createLLMClient>;

interface BootstrapProgress {
  name: string;
  label: string;
  status: string;
}

interface BootstrapProgressState {
  key: string;
  status: string;
  progress: BootstrapProgress | null;
  error: string;
}

interface BootstrapOptions {
  knowledgeData: { qaData: unknown[] };
  baseDataSignature: string;
  searchClient: SearchClientLike;
  onProgress?: (progress: BootstrapProgress) => void;
  timeoutMs?: number;
  signal?: AbortSignal;
}

interface ChatOrchestratorDeps {
  getSearchClient: () => SearchClientLike | null;
  isIndexReady: () => boolean;
  getBundledKnowledge: () => KnowledgeEntry[];
  onSearchError?: (error: unknown) => void;
  hybridSearch?: (question: string) => Promise<GenerationKnowledgeRecord[]>;
  lexicalSearch?: (question: string) => Promise<GenerationKnowledgeRecord[]>;
}

interface ChatControllerConfig {
  isTyping?: boolean;
  isStreaming?: boolean;
  isDataLoading?: boolean;
  isTypingRef?: { current: boolean } | null;
  isStreamingRef?: { current: boolean } | null;
  isDataLoadingRef?: { current: boolean } | null;
  setMessages: (updater: ChatMessage[] | ((prev: ChatMessage[]) => ChatMessage[])) => void;
  messages?: ChatMessage[];
  getMessages?: (() => ChatMessage[]) | undefined;
  knowledgeData: { qaData: KnowledgeEntry[] };
  searchClientRef: { current: SearchClientLike | null };
  indexReadyRef: { current: boolean };
  clearAllTimers: () => void;
  setIsTyping: (value: boolean) => void;
  setIsStreaming: (value: boolean) => void;
  appendBotReply: (text: string) => void;
  handleLearnCommand: (args: string) => void;
  handleImportButtonClick: () => void;
  handleExportButtonClick: () => void;
  clearLLMIdleUnload: () => void;
  thinkingTimerRef: { current: ReturnType<typeof setTimeout> | null };
  llmState?: LLMRuntimeState | null;
  llmStatusRef?: { current: string } | null;
  llmClientRef: { current: LLMClientLike | null };
  setUnknownQuestions: (items: ReturnType<typeof loadUnknownQuestions>) => void;
  startTypewriterReply: (text: string, metadata?: Record<string, unknown>) => void;
  scheduleLLMIdleUnload: () => void;
  beginLLMGeneration: () => number;
  activeBotIdRef: { current: string | null };
  setLLMState: (updater: LLMRuntimeState | ((prev: LLMRuntimeState) => LLMRuntimeState)) => void;
  isCurrentLLMGeneration: (generationId: number) => boolean;
  stopStreamingCleanly: () => void;
  clearConversation: () => void;
  beginConversationTurn?: () => number;
  isCurrentConversationTurn?: (turnId: number) => boolean;
  streamFlushRef?: { current: (() => void) | null } | null;
  streamRafCancelRef?: { current: (() => void) | null } | null;
}

interface UseChatConversationDeps {
  llmState: { status: string };
  llmClientRef: { current: LLMClientLike | null };
  invalidateLLMGeneration: () => void;
  clearLLMIdleUnload: () => void;
  stopLLMGeneration: () => Promise<void>;
  scheduleLLMIdleUnload: () => void;
}

interface UseDemiBootstrapOptions {
  knowledgeData: { qaData: unknown[] };
  baseDataSignature: string;
  searchClientRef: { current: SearchClientLike | null };
  indexReadyRef: { current: boolean };
  onInitialized: (result: unknown) => void;
  onFailure: (error: unknown) => void;
}

export interface LLMRuntimeState {
  status: string;
  progress: { status?: string; progress?: number; [key: string]: unknown } | null;
  error: string;
  modelId: string;
  device: string | null;
  dtype: string | null;
  cached: boolean | null;
}

export interface EmbeddingRuntimeState {
  status: string;
  progress: { stage?: string; progress?: number; processed?: number; total?: number; [key: string]: unknown } | null;
  error: string;
}

export function createMessageId(prefix = 'msg') {
  messageIdSequence += 1;
  return `${prefix}-${Date.now().toString(36)}-${messageIdSequence}`;
}

export function formatMessageTime(date = new Date()) {
  const value = date instanceof Date ? date : new Date(date);
  if (Number.isNaN(value.getTime())) return '00:00';
  return `${String(value.getHours()).padStart(2, '0')}:${String(value.getMinutes()).padStart(2, '0')}`;
}

export function getNextStreamIndex(total: number, current: number, step = 3) {
  if (typeof total !== 'number' || total <= 0) return 0;
  return Math.min(total, Math.max(0, current || 0) + Math.max(1, step || 1));
}

export function parseSlashCommand(rawText: string) {
  if (typeof rawText !== 'string') return null;
  const trimmed = rawText.trim();
  const match = trimmed.match(/^\/([a-z]+)(?:\s+([\s\S]*))?$/i);
  if (!match) return null;
  return {
    name: match[1].toLowerCase(),
    args: (match[2] ?? '').trim(),
  };
}

export const HELP_COMMAND_MESSAGE =
  'Lệnh hỗ trợ:\n' +
  '/learn [câu hỏi] | [câu trả lời] — dạy kiến thức mới\n' +
  '/import — chọn demi-knowledge.json; đồng bộ kho kiến thức\n' +
  '/export — tải dữ liệu kiến thức đã hợp nhất\n' +
  '/clear — xóa cuộc trò chuyện hiện tại\n' +
  '/help — xem hướng dẫn\n\n' +
  'Phím tắt tiện lợi:\n' +
  'Ctrl/Cmd + K — mở Quản lý học tập và tìm nhanh tri thức\n' +
  'Esc — dừng phản hồi ngay hoặc đóng hộp thoại đang mở\n' +
  'Mũi tên lên / xuống (↑/↓) — gọi lại câu hỏi gần nhất khi ô nhập trống\n\n' +
  'Dùng mục Học tập để lọc nguồn/danh mục, xem trước, sao lưu hoặc khôi phục dữ liệu.\n' +
  'Dữ liệu /learn được lưu trong trình duyệt hiện tại. Muốn cập nhật dữ liệu đóng gói, hãy /export, kiểm tra nội dung rồi cập nhật dự án.';

const CONVERSATIONAL_FILLER_TOKENS = new Set([
  'ban', 'minh', 'toi', 'em', 'anh', 'chi',
  'cua', 'la', 'co', 'khong', 'the', 'vay', 'nao', 'gi', 'sao',
  'nhu', 'voi', 'cho', 'duoc', 'hay', 'va', 'nay', 'kia', 'do', 'thi', 'ma',
  'o', 'trong', 'ra', 'vao', 've', 'de', 'khi', 'neu', 'ai', 'dau',
  'nha', 'nhe', 'roi',
  'is', 'are', 'am', 'i', 'me', 'my', 'you', 'it', 'this', 'that',
  'how', 'what', 'why', 'when', 'where', 'who', 'please',
  'a', 'an', 'and', 'or', 'to', 'of', 'in', 'on', 'for', 'with',
]);

function extractSignificantTokens(text: string) {
  return extractKeywords(normalizeSearchText(text)).filter(
    (token) => token.length >= 2 && !CONVERSATIONAL_FILLER_TOKENS.has(token)
  );
}

const GREETING_OR_ACK_PHRASES = new Set([
  'xin chao', 'xin chao demi', 'xin chao ban', 'chao', 'chao ban', 'chao demi',
  'chao em', 'chao anh', 'chao chi', 'hello', 'hi', 'hey', 'hi demi', 'hello demi',
  'chao buoi sang', 'chao buoi chieu', 'chao buoi toi', 'cam on', 'cam on ban',
  'cam on demi', 'cam on nhe', 'cam on nha', 'cam on nhieu', 'thanks', 'thank you',
  'ok', 'oke', 'okay', 'ok ban', 'ok nhe', 'vang', 'vang a', 'da', 'da vang',
  'u', 'um', 'uh', 'tam biet', 'bye', 'goodbye', 'ban khoe khong', 'khoe khong',
  'rat vui duoc gap ban', 'tot lam', 'hay qua', 'duoc roi', 'hieu roi',
]);

const FOLLOW_UP_START_PATTERN =
  /^(?:vay|the|con|the con|vay thi|ngoai ra|them nua|chi tiet|cu the|giai thich them|noi them|ro hon|vi du|tai sao vay|vi sao the|nhu the nao|ra sao|bao nhieu|la sao|nghia la gi)\b/i;

const FOLLOW_UP_DEICTIC_PATTERN =
  /\b(?:kia|ay|no|cai do|viec do|truong hop do|truong hop kia|van de do|quy dinh do|dieu do|chu de do|muc do|khoan do|truong hop nay|van de nay|quy dinh nay|dieu nay|cai nay|viec nay|chi tiet hon|cu the hon|the nao)\b/i;

function normalizeForGreetingCheck(text: string): string {
  return foldVietnameseText(text)
    .replace(/[^\p{L}\p{N}\s]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function isSocialGreetingOrFiller(text: unknown): boolean {
  if (typeof text !== 'string') return true;
  if (wasmChatEngine?.isSocialGreetingOrFiller) {
    try {
      return wasmChatEngine.isSocialGreetingOrFiller(text);
    } catch {
      // Fall back to TypeScript implementation if WASM call fails.
    }
  }
  const trimmed = text.trim();
  if (!trimmed) return true;
  const normalized = normalizeForGreetingCheck(trimmed);
  if (!normalized) return true;
  if (GREETING_OR_ACK_PHRASES.has(normalized)) return true;

  const strippedGreetingPrefix = normalized
    .replace(/^(?:xin chao|chao|hello|hi|hey|cam on|thanks|thank you|ok|oke|okay|vang|da)\b\s*/i, '')
    .replace(/\b(?:demi|ban|em|anh|chi|nhe|nha|a|oi|nhieu|rat nhieu)\b/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!strippedGreetingPrefix || GREETING_OR_ACK_PHRASES.has(strippedGreetingPrefix)) {
    return true;
  }
  return false;
}

function isValidExpansionCandidateMessage(message: ChatMessage | null | undefined): string | null {
  if (!message || message.isError || message.isStreaming) return null;
  const isUser = message.sender === 'user' || message.role === 'user';
  if (!isUser) return null;
  const rawText = typeof message.text === 'string'
    ? message.text
    : (typeof message.content === 'string' ? message.content : '');
  const trimmed = rawText.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith('/') || parseSlashCommand(trimmed) !== null) return null;
  if (isSocialGreetingOrFiller(trimmed)) return null;
  return trimmed;
}

function needsConversationalExpansion(query: string): boolean {
  const trimmed = query.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith('/') || parseSlashCommand(trimmed) !== null) return false;
  if (isSocialGreetingOrFiller(trimmed)) return false;

  const folded = normalizeForGreetingCheck(trimmed);
  if (FOLLOW_UP_START_PATTERN.test(folded) || FOLLOW_UP_DEICTIC_PATTERN.test(folded)) {
    return true;
  }

  const tokens = tokenizeDemfText(trimmed);
  const identifiers = extractDocumentIdentifiers(trimmed);
  if (tokens.length <= 4 && identifiers.length === 0) {
    const meaningful = extractSignificantTokens(trimmed);
    return meaningful.length <= 2;
  }
  return false;
}

export function expandConversationalQuery(
  currentQuery: string,
  rawMessages: ChatMessage[] = [],
  excludeIds: string[] = [],
): { expandedQuery: string; contextQuestions: string[]; wasExpanded: boolean } {
  const cleanQuery = typeof currentQuery === 'string' ? currentQuery.trim() : '';
  if (wasmChatEngine?.expandConversationalQuery) {
    try {
      const compactHistory = (Array.isArray(rawMessages) ? rawMessages : []).map((item) => ({
        id: typeof item?.id === 'string' ? item.id : undefined,
        sender: typeof item?.sender === 'string' ? item.sender : undefined,
        role: typeof item?.role === 'string' ? item.role : undefined,
        text: typeof item?.text === 'string' ? item.text : undefined,
        content: typeof item?.content === 'string' ? item.content : undefined,
        isError: Boolean(item?.isError),
        isStreaming: Boolean(item?.isStreaming),
      }));
      const rawJson = wasmChatEngine.expandConversationalQuery(
        cleanQuery,
        JSON.stringify(compactHistory),
        JSON.stringify(excludeIds.filter(Boolean)),
      );
      const parsed = JSON.parse(rawJson) as {
        expandedQuery?: unknown;
        contextQuestions?: unknown;
        wasExpanded?: unknown;
      };
      if (
        typeof parsed?.expandedQuery === 'string' &&
        Array.isArray(parsed?.contextQuestions) &&
        typeof parsed?.wasExpanded === 'boolean'
      ) {
        return {
          expandedQuery: parsed.expandedQuery,
          contextQuestions: parsed.contextQuestions.filter(
            (q): q is string => typeof q === 'string',
          ),
          wasExpanded: parsed.wasExpanded,
        };
      }
    } catch {
      // Fall back to TypeScript implementation if WASM call fails.
    }
  }
  if (!cleanQuery || !needsConversationalExpansion(cleanQuery)) {
    return {
      expandedQuery: cleanQuery,
      contextQuestions: [],
      wasExpanded: false,
    };
  }

  const excluded = new Set(excludeIds.filter(Boolean));
  const history = Array.isArray(rawMessages) ? rawMessages : [];
  const validPriorQuestions: string[] = [];

  for (let i = history.length - 1; i >= 0; i -= 1) {
    const item = history[i];
    if (item?.id && excluded.has(item.id)) continue;
    const candidateText = isValidExpansionCandidateMessage(item);
    if (!candidateText) continue;
    validPriorQuestions.push(candidateText);
    if (validPriorQuestions.length === 1 && !needsConversationalExpansion(candidateText)) {
      break;
    }
    if (validPriorQuestions.length >= 2) {
      break;
    }
  }

  if (validPriorQuestions.length === 0) {
    return {
      expandedQuery: cleanQuery,
      contextQuestions: [],
      wasExpanded: false,
    };
  }

  const contextQuestions = validPriorQuestions.reverse();
  const expandedQuery = sliceTextHeadSafe(`${contextQuestions.join(' ')} ${cleanQuery}`, 600);
  return {
    expandedQuery,
    contextQuestions,
    wasExpanded: true,
  };
}

export function isValidKnowledgeSourceLabel(source: unknown): boolean {
  if (typeof source !== 'string') return false;
  const trimmed = source.trim();
  if (!trimmed) return false;
  return (KNOWLEDGE_SOURCES as readonly string[]).includes(trimmed) || trimmed === 'user_learning';
}

function getCoverageMeaningfulTokenCount(query: string): number {
  const tokens = tokenizeDemfText(query);
  const seen = new Set<string>();
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    const folded = foldVietnameseText(tok);
    if (CONVERSATIONAL_FILLER_TOKENS.has(folded)) continue;
    if (!/\d/.test(tok) && tok.length < 2) continue;
    seen.add(folded);
  }
  return seen.size;
}

export function evaluateDirectAnswerCoverage(
  query: string,
  entry: KnowledgeEntry | ChatContextEntry | null | undefined,
  precomputedCoverage?: number,
  matchedIdentifiers?: string[],
): boolean {
  if (!entry || typeof entry.answer !== 'string' || !entry.answer.trim()) return false;
  const cleanQuery = typeof query === 'string' ? query.trim() : '';
  if (!cleanQuery) return false;

  const normalizedQuery = normalizeSearchText(cleanQuery);
  const normalizedEntryQuestion = typeof entry.question === 'string'
    ? normalizeSearchText(entry.question)
    : '';
  if (normalizedQuery && normalizedEntryQuestion && normalizedQuery === normalizedEntryQuestion) {
    return true;
  }

  const coverage = typeof precomputedCoverage === 'number' && Number.isFinite(precomputedCoverage)
    ? precomputedCoverage
    : computeQueryCoverage(
        cleanQuery,
        typeof entry.question === 'string' ? entry.question : '',
        entry.answer,
        entry.keywords,
      );

  const meaningfulCount = getCoverageMeaningfulTokenCount(cleanQuery);
  if (meaningfulCount >= 6) {
    const matchedApprox = Math.round(coverage * meaningfulCount);
    if ((matchedIdentifiers?.length ?? 0) > 0 && matchedApprox <= 2) {
      return false;
    }
    return coverage >= 0.58;
  }
  if (meaningfulCount >= 3) {
    return coverage >= 0.5;
  }
  if (meaningfulCount >= 1) {
    return coverage >= 0.5;
  }
  return Boolean(normalizedEntryQuestion && normalizedQuery && normalizedEntryQuestion === normalizedQuery);
}

export function formatTier1DirectAnswer(entry: KnowledgeEntry | ChatContextEntry): string {
  const answerText = typeof entry.answer === 'string' ? entry.answer.trim() : '';
  const sourceLabel = formatKnowledgeSourceLabel(entry.source, 'origin');
  if (!answerText) return '';
  if (/(?:^|\n)Nguồn:\s*/u.test(answerText)) {
    return answerText;
  }
  return `${answerText}\n\nNguồn: ${sourceLabel}`;
}

export interface AnswerTierEvaluation {
  tier: 1 | 2 | 3;
  score: number;
  directAnswerEligible: boolean;
  useLLM: boolean;
  reason: string;
}

export function evaluateAnswerTier(
  result: ChatAnswerResult | null | undefined,
  query = '',
  options?: { llmLoaded?: boolean },
): AnswerTierEvaluation {
  const entry = result?.entry ?? null;
  if (wasmChatEngine?.evaluateAnswerTier) {
    try {
      const safeKeywords = Array.isArray(entry?.keywords)
        ? entry.keywords.filter((item): item is string => typeof item === 'string')
        : [];
      const rawJson = wasmChatEngine.evaluateAnswerTier(
        JSON.stringify({
          score: typeof result?.score === 'number' && Number.isFinite(result.score) ? result.score : null,
          query,
          resultQuestion: typeof result?.question === 'string' ? result.question : '',
          entryQuestion: typeof entry?.question === 'string' ? entry.question : '',
          entryAnswer: typeof entry?.answer === 'string' ? entry.answer : '',
          entrySource: typeof entry?.source === 'string' ? entry.source : '',
          entryKeywords: safeKeywords,
          questionCoverage:
            typeof result?.questionCoverage === 'number' && Number.isFinite(result.questionCoverage)
              ? result.questionCoverage
              : null,
          matchedIdentifiers: Array.isArray(result?.matchedIdentifiers) ? result.matchedIdentifiers : [],
          llmLoaded: Boolean(options?.llmLoaded),
        }),
      );
      const parsed = JSON.parse(rawJson) as {
        tier?: unknown;
        score?: unknown;
        directAnswerEligible?: unknown;
        useLLM?: unknown;
        reason?: unknown;
      };
      if (
        (parsed?.tier === 1 || parsed?.tier === 2 || parsed?.tier === 3) &&
        typeof parsed?.score === 'number' &&
        typeof parsed?.directAnswerEligible === 'boolean' &&
        typeof parsed?.useLLM === 'boolean' &&
        typeof parsed?.reason === 'string'
      ) {
        return {
          tier: parsed.tier,
          score: parsed.score,
          directAnswerEligible: parsed.directAnswerEligible,
          useLLM: parsed.useLLM,
          reason: parsed.reason,
        };
      }
    } catch {
      // Fall back to TypeScript implementation if WASM call fails.
    }
  }
  const rawScore = typeof result?.score === 'number' && Number.isFinite(result.score)
    ? Math.min(1, Math.max(0, result.score))
    : 0;
  const hasValidAnswer = Boolean(entry && typeof entry.answer === 'string' && entry.answer.trim());
  const hasValidSource = Boolean(entry && isValidKnowledgeSourceLabel(entry.source));

  if (!result || rawScore < TIER2_LLM_THRESHOLD || !hasValidAnswer) {
    return {
      tier: 3,
      score: rawScore,
      directAnswerEligible: false,
      useLLM: false,
      reason: 'insufficient_score',
    };
  }

  if (rawScore >= TIER1_DIRECT_THRESHOLD) {
    const coverageOk = evaluateDirectAnswerCoverage(
      query || (typeof result.question === 'string' ? result.question : ''),
      entry,
      result.questionCoverage,
      result.matchedIdentifiers,
    );
    if (hasValidSource && coverageOk) {
      return {
        tier: 1,
        score: rawScore,
        directAnswerEligible: true,
        useLLM: false,
        reason: 'direct_high_confidence',
      };
    }
    return {
      tier: 2,
      score: rawScore,
      directAnswerEligible: false,
      useLLM: true,
      reason: !hasValidSource ? 'invalid_source' : 'insufficient_coverage',
    };
  }

  return {
    tier: 2,
    score: rawScore,
    directAnswerEligible: false,
    useLLM: true,
    reason: 'medium_confidence_synthesis',
  };
}

function isCandidateRelevantToQuery(
  item: KnowledgeEntry | ChatContextEntry | null | undefined,
  query: string,
  querySignificantTokens: string[],
) {
  if (!item || typeof item.answer !== 'string' || !item.answer.trim()) return false;
  const score = (item as { score?: unknown }).score;
  if (typeof score === 'number' && Number.isFinite(score) && score >= 0.45) {
    return true;
  }
  const lexicalScore = (item as { lexicalScore?: unknown }).lexicalScore;
  if (typeof lexicalScore === 'number' && Number.isFinite(lexicalScore) && lexicalScore >= 0.45) {
    return true;
  }

  const phrases = [
    item.question,
    ...(Array.isArray(item.keywords) ? item.keywords : []),
  ].filter((phrase): phrase is string => typeof phrase === 'string' && Boolean(phrase.trim()));

  if (!phrases.length) return false;
  if (phrases.some((phrase) => calculateSimilarity(query, phrase) >= 0.30)) {
    return true;
  }

  const queryIdents = new Set(extractDocumentIdentifiers(query));
  if (queryIdents.size > 0) {
    const itemIdents = extractDocumentIdentifiers([phrases.join(' '), item.answer].join(' '));
    if (itemIdents.some((ident) => queryIdents.has(ident))) {
      return true;
    }
  }

  if (querySignificantTokens.length < 1) {
    return false;
  }

  const candidateTokens = new Set(extractSignificantTokens(phrases.join(' ')));
  let matchedCount = 0;
  for (const token of querySignificantTokens) {
    if (candidateTokens.has(token)) matchedCount += 1;
  }
  if (matchedCount >= 2) {
    return true;
  }
  // Cho phép khớp 1 từ khóa đặc trưng (ví dụ tên riêng "demi") khi nó xuất hiện ở câu hỏi.
  if (matchedCount === 1) {
    const foldedQueryTokens = new Set(querySignificantTokens.map(foldVietnameseText));
    const questionTokens = extractSignificantTokens(String(item.question || '')).map(foldVietnameseText);
    return questionTokens.some((token) => token.length >= 3 && foldedQueryTokens.has(token));
  }
  return false;
}

function selectRelevantContextEntries(
  result: ChatAnswerResult | null | undefined,
  retrievedContext: ChatContextEntry[] = [],
  query = '',
) {
  const candidates = Array.isArray(retrievedContext) ? retrievedContext : [];
  const hasPrimaryEntry = (result?.status === 'matched' || result?.status === 'ambiguous') && Boolean(result?.entry);
  const matchedEntryId = result?.entry?.id;
  const matchedEntrySource = result?.entry?.source;
  const querySignificantTokens = query ? extractSignificantTokens(query) : [];

  const relevantSecondary = candidates.filter((item) => {
    if (hasPrimaryEntry && item.id === matchedEntryId && (!matchedEntrySource || !item.source || item.source === matchedEntrySource)) {
      return false;
    }
    return isCandidateRelevantToQuery(item, query, querySignificantTokens);
  });

  return [
    ...(hasPrimaryEntry && result?.entry ? [result.entry as KnowledgeEntry] : []),
    ...relevantSecondary,
  ].slice(0, 3) as Array<KnowledgeEntry | ChatContextEntry>;
}

export function buildLLMContext(
  result: ChatAnswerResult | null | undefined,
  retrievedContext: ChatContextEntry[] = [],
  query = '',
  { includeSource = false }: { includeSource?: boolean } = {},
) {
  return selectRelevantContextEntries(result, retrievedContext, query).map((item, index) => ({
    title: item.question || item.id || `Tài liệu ${index + 1}`,
    content: item.answer || (Array.isArray(item.keywords) ? item.keywords.join(', ') : ''),
    ...(includeSource && typeof item.source === 'string' && item.source.trim()
      ? { source: item.source.trim() }
      : {}),
  }));
}

export function buildMessageCitations(
  result: ChatAnswerResult | null | undefined,
  retrievedContext: ChatContextEntry[] = [],
  query = '',
) {
  const seen = new Set<string>();
  const citations: ChatCitation[] = [];
  const pushItem = (
    item: KnowledgeEntry | ChatContextEntry | null | undefined,
    score: number | null | undefined = null,
  ) => {
    if (!item || typeof item !== 'object') return;
    const question = typeof item.question === 'string' && item.question.trim()
      ? item.question.trim()
      : (typeof item.title === 'string' && item.title.trim() ? item.title.trim() : '');
    const answer = typeof item.answer === 'string' ? item.answer.trim() : '';
    if (!question || !answer) return;
    const key = `${item.id || ''}::${question}`;
    if (seen.has(key)) return;
    seen.add(key);
    citations.push({
      ...(typeof item.id === 'string' && item.id ? { id: item.id } : {}),
      question,
      answer: sliceTextHeadSafe(answer, 320),
      source: (item.source || 'bundled') as string,
      categoryId: (item.categoryId || item.category || 'general') as string,
      ...(typeof score === 'number' && Number.isFinite(score) ? { score } : {}),
    });
  };

  if ((result?.status === 'matched' || result?.status === 'ambiguous') && result?.entry) {
    pushItem(result.entry, result.score);
  }
  for (const item of selectRelevantContextEntries(result, retrievedContext, query)) {
    if (citations.length >= 3) break;
    pushItem(item, item?.id && item.id === result?.entry?.id ? result.score : null);
  }
  return citations.slice(0, 3);
}

export function createChatOrchestrator({
  getSearchClient,
  isIndexReady,
  getBundledKnowledge,
  onSearchError = () => {},
  hybridSearch = searchKnowledgeHybridCandidates,
  lexicalSearch = searchKnowledgeCandidates,
}: ChatOrchestratorDeps) {
  return {
    async retrieve(question: string) {
      try {
        const searchClient = getSearchClient();
        if (isIndexReady() && searchClient) {
          const searchResult = await searchClient.searchDetailed(question) as {
            result: ChatAnswerResult;
            candidates?: ChatContextEntry[];
          };
          return {
            result: searchResult.result,
            retrievedContext: searchResult.candidates || [],
          };
        }

        const candidates = await hybridSearch(question);
        return {
          result: findBestAnswer(question, candidates) as ChatAnswerResult,
          retrievedContext: candidates.slice(0, 3),
        };
      } catch (error) {
        onSearchError(error);
        try {
          const candidates = await lexicalSearch(question);
          return {
            result: findBestAnswer(question, candidates) as ChatAnswerResult,
            retrievedContext: candidates.slice(0, 3),
          };
        } catch (fallbackError) {
          onSearchError(fallbackError);
          const bundled = getBundledKnowledge().map((item) => (
            item && typeof item === 'object' && !item.source
              ? { ...item, source: 'bundled' }
              : item
          ));
          return {
            result: findBestAnswer(question, bundled) as ChatAnswerResult,
            retrievedContext: [],
          };
        }
      }
    },

    shouldUseLLM(result: ChatAnswerResult, llmStatus: string, query = '') {
      if (llmStatus !== 'loaded') return false;
      const evaluation = evaluateAnswerTier(result, query);
      return evaluation.tier === 2 && evaluation.useLLM;
    },
  };
}

export function createChatController({
  isTyping = false,
  isStreaming = false,
  isDataLoading = false,
  isTypingRef = null,
  isStreamingRef = null,
  isDataLoadingRef = null,
  setMessages,
  messages = [],
  getMessages = undefined,
  knowledgeData,
  searchClientRef,
  indexReadyRef,
  clearAllTimers,
  setIsTyping,
  setIsStreaming,
  appendBotReply,
  handleLearnCommand,
  handleImportButtonClick,
  handleExportButtonClick,
  clearLLMIdleUnload,
  thinkingTimerRef,
  llmState = null,
  llmStatusRef = null,
  llmClientRef,
  setUnknownQuestions,
  startTypewriterReply,
  scheduleLLMIdleUnload,
  beginLLMGeneration,
  activeBotIdRef,
  setLLMState,
  isCurrentLLMGeneration,
  stopStreamingCleanly,
  clearConversation,
  beginConversationTurn = () => 1,
  isCurrentConversationTurn = () => true,
  streamFlushRef = null,
  streamRafCancelRef = null,
}: ChatControllerConfig) {
  const getLiveLLMStatus = () => llmStatusRef?.current ?? llmState?.status ?? 'not-loaded';
  const isBusy = () => Boolean(
    (isTypingRef ? isTypingRef.current : isTyping) ||
    (isStreamingRef ? isStreamingRef.current : isStreaming) ||
    (isDataLoadingRef ? isDataLoadingRef.current : isDataLoading)
  );
  const orchestrator = createChatOrchestrator({
    getSearchClient: () => searchClientRef.current,
    isIndexReady: () => indexReadyRef.current,
    getBundledKnowledge: () => knowledgeData.qaData,
    onSearchError: (error) => {
      if (isSearchClientDisposedError(error)) return;
      console.warn('Demi: tìm kiếm thất bại; đang dùng phương án dự phòng.', error);
    },
  });

  const handleClearHistory = () => {
    stopStreamingCleanly();
    clearConversation();
  };

  const executeCommand = (command: { name: string; args: string }) => {
    clearAllTimers();
    setIsTyping(false);
    setIsStreaming(false);

    switch (command.name) {
      case 'help':
      case 'lenh':
        appendBotReply(HELP_COMMAND_MESSAGE);
        return;
      case 'learn':
        handleLearnCommand(command.args);
        return;
      case 'import':
        handleImportButtonClick();
        return;
      case 'export':
        handleExportButtonClick();
        return;
      case 'clear':
        handleClearHistory();
        return;
      default:
        appendBotReply('Không nhận diện được lệnh. Gõ /help để xem lệnh hỗ trợ.');
    }
  };

  const handleSendMessage = (rawText: string) => {
    const cleanText = typeof rawText === 'string' ? rawText.trim() : '';
    if (!cleanText || isBusy()) return;

    const command = parseSlashCommand(cleanText);
    if (command && command.name === 'clear') {
      handleClearHistory();
      return;
    }

    const userMsg = {
      id: createMessageId('user'),
      sender: 'user',
      text: cleanText,
      time: formatMessageTime(new Date()),
    };
    setMessages((prev) => [...prev, userMsg]);

    if (command) {
      executeCommand(command);
      return;
    }

    const rawMessagesBeforeTurn = typeof getMessages === 'function' ? getMessages() : messages;
    const { expandedQuery: retrievalQuery } = expandConversationalQuery(
      cleanText,
      rawMessagesBeforeTurn,
      [userMsg.id],
    );

    const turnId = beginConversationTurn();
    clearLLMIdleUnload();
    setIsTyping(true);
    clearAllTimers();
    const startDelayMs = getLiveLLMStatus() === 'loaded' ? 0 : 120;
    thinkingTimerRef.current = setTimeout(async () => {
      thinkingTimerRef.current = null;
      if (!isCurrentConversationTurn(turnId)) return;

      let result: ChatAnswerResult;
      let retrievedContext: ChatContextEntry[];
      try {
        ({ result, retrievedContext } = await orchestrator.retrieve(retrievalQuery));
      } catch (retrieveError) {
        if (!isCurrentConversationTurn(turnId)) return;
        setIsTyping(false);
        setIsStreaming(false);
        appendBotReply(`Không thể tra cứu kiến thức lúc này: ${formatErrorMessage(retrieveError)}`);
        return;
      }
      if (!isCurrentConversationTurn(turnId)) return;

      const liveStatus = getLiveLLMStatus();
      const tierEval = evaluateAnswerTier(result, cleanText, { llmLoaded: liveStatus === 'loaded' });
      const isTier3Insufficient = tierEval.tier === 3;

      if (isTier3Insufficient) {
        recordUnknownQuestion(cleanText);
        setUnknownQuestions(loadUnknownQuestions());
      }

      const shouldUseGroundedLLM = orchestrator.shouldUseLLM(result, liveStatus, cleanText);
      const isLLMFallback = isTier3Insufficient && liveStatus === 'loaded' && Boolean(llmClientRef.current);
      const shouldUseLLM = shouldUseGroundedLLM || isLLMFallback;
      const llmContext = shouldUseLLM
        ? buildLLMContext(result, retrievedContext, retrievalQuery, { includeSource: true })
        : [];
      const citations = isTier3Insufficient && llmContext.length === 0
        ? []
        : buildMessageCitations(result, retrievedContext, retrievalQuery);

      if (!shouldUseLLM || !llmClientRef.current) {
        const entrySource = result.entry?.source || '';
        const isUserLearned = entrySource === 'learned' || entrySource === 'user_learning';
        if (isTier3Insufficient || !result.entry?.answer) {
          startTypewriterReply(
            TIER3_INSUFFICIENT_DATA_MESSAGE,
            { aiMode: 'knowledge', unknownQuestion: cleanText },
          );
        } else {
          const directAnswerText = tierEval.tier === 1 || isValidKnowledgeSourceLabel(entrySource)
            ? formatTier1DirectAnswer(result.entry)
            : String(result.entry.answer || result.answer);
          startTypewriterReply(
            directAnswerText,
            {
              aiMode: 'knowledge',
              ...(entrySource ? { knowledgeSource: entrySource } : {}),
              ...(isUserLearned ? { knowledgeOrigin: 'user_learning' } : {}),
              ...(citations.length ? { citations } : {}),
            },
          );
        }
        if (llmClientRef.current && ['loaded', 'error'].includes(liveStatus)) {
          scheduleLLMIdleUnload();
        }
        return;
      }

      const generationId = beginLLMGeneration();
      const botId = createMessageId('bot-llm');
      activeBotIdRef.current = botId;
      setIsTyping(false);
      setIsStreaming(true);
      setLLMState((current: LLMRuntimeState) => ({ ...current, status: 'generating', error: '' }));
      setMessages((prev) => [
        ...prev,
        {
          id: botId,
          sender: 'bot',
          text: '',
          time: formatMessageTime(new Date()),
          isStreaming: true,
          aiMode: 'llm',
          ...(isLLMFallback
            ? {
                llmFallback: true,
                llmFallbackNote: LLM_LOCAL_FALLBACK_NOTE,
                unknownQuestion: cleanText,
              }
            : {}),
          ...(citations.length ? { citations } : {}),
        },
      ]);

      const nowMs = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
      let streamStartedAt = 0;
      let streamedTokenCount = 0;
      const computeSpeedMeta = () => {
        if (streamedTokenCount <= 0 || !streamStartedAt) return {};
        const elapsedSec = Math.max(0.05, (nowMs() - streamStartedAt) / 1000);
        return {
          tokenCount: streamedTokenCount,
          tokensPerSec: Number((streamedTokenCount / elapsedSec).toFixed(1)),
        };
      };

      let pendingTokenBuffer = '';
      let pendingTokenRaf: number | null = null;
      const cancelPendingTokenFlush = () => {
        if (pendingTokenRaf !== null && typeof cancelAnimationFrame === 'function') {
          cancelAnimationFrame(pendingTokenRaf);
          pendingTokenRaf = null;
        }
      };
      const takePendingTokens = () => {
        const buffered = pendingTokenBuffer;
        pendingTokenBuffer = '';
        return buffered;
      };
      const flushPendingTokens = () => {
        cancelPendingTokenFlush();
        const buffered = takePendingTokens();
        if (!buffered) return;
        const speedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((message) =>
          message.id === botId
            ? { ...message, text: message.text + buffered, isStreaming: true, ...speedMeta }
            : message
        ));
      };
      const flushStream = () => {
        cancelPendingTokenFlush();
        const buffered = takePendingTokens();
        const speedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((message) =>
          message.id === botId
            ? {
                ...message,
                text: message.text + buffered,
                isStreaming: false,
                stopped: true,
                ...speedMeta,
              }
            : message
        ));
      };
      if (streamFlushRef) {
        streamFlushRef.current = flushStream;
      }
      if (streamRafCancelRef) {
        streamRafCancelRef.current = cancelPendingTokenFlush;
      }

      try {
        const rawMessages = typeof getMessages === 'function' ? getMessages() : messages;
        const history = normalizeConversationHistory(rawMessages, {
          excludeIds: [userMsg.id, botId],
        });
        const generationResult = await llmClientRef.current.generate({
          prompt: cleanText,
          history,
          context: llmContext,
          ...(isLLMFallback && llmContext.length === 0 ? { fallbackMode: true } : {}),
        }, {
          onToken: (token) => {
            if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId) || !token) return;
            if (!streamStartedAt) streamStartedAt = nowMs();
            streamedTokenCount += 1;
            pendingTokenBuffer += token;
            if (typeof requestAnimationFrame !== 'function') {
              flushPendingTokens();
              return;
            }
            if (pendingTokenRaf === null) {
              pendingTokenRaf = requestAnimationFrame(() => {
                pendingTokenRaf = null;
                if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) {
                  pendingTokenBuffer = '';
                  return;
                }
                flushPendingTokens();
              });
            }
          },
          onReset: () => {
            cancelPendingTokenFlush();
            pendingTokenBuffer = '';
            streamStartedAt = 0;
            streamedTokenCount = 0;
            if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
            setMessages((prev) => prev.map((message) =>
              message.id === botId ? { ...message, text: '' } : message
            ));
          },
        }) as LLMGenerateResult;

        cancelPendingTokenFlush();
        const remainingTokens = takePendingTokens();
        if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
        const finalSpeedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((message) =>
          message.id === botId
            ? {
                ...message,
                text: message.text + remainingTokens,
                isStreaming: false,
                ...finalSpeedMeta,
              }
            : message
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current: LLMRuntimeState) => generationResult?.workerReset
          ? {
              ...current,
              status: 'not-loaded',
              device: null,
              dtype: null,
              cached: null,
              error: '',
            }
          : {
              ...current,
              status: 'loaded',
              device: generationResult.device ?? current.device,
              dtype: generationResult.dtype ?? current.dtype,
            });
        scheduleLLMIdleUnload();
      } catch (error) {
        cancelPendingTokenFlush();
        const remainingTokens = takePendingTokens();
        if (!isCurrentLLMGeneration(generationId) || !isCurrentConversationTurn(turnId)) return;
        const message = formatErrorMessage(error, 'Lỗi suy luận không xác định.');
        const errorCode = error !== null && typeof error === 'object'
          ? (error as { code?: unknown }).code
          : undefined;
        if (
          errorCode === LLM_MEMORY_EXHAUSTED_CODE &&
          tierEval.tier <= 2 &&
          result.entry?.answer
        ) {
          const source = String(result.entry.source || '');
          const fallbackAnswer = tierEval.tier === 1
            ? formatTier1DirectAnswer(result.entry)
            : String(result.entry.answer || result.answer);
          setMessages((prev) => prev.map((item) =>
            item.id === botId
              ? {
                  ...item,
                  text: `${fallbackAnswer}\n\n${LLM_MEMORY_EXHAUSTED_NOTE}`,
                  isError: false,
                  isStreaming: false,
                  aiMode: 'knowledge',
                  ...(source ? { knowledgeSource: source } : {}),
                  ...(citations.length ? { citations } : {}),
                }
              : item
          ));
          activeBotIdRef.current = null;
          setIsStreaming(false);
          setLLMState((current: LLMRuntimeState) => ({
            ...current,
            status: 'not-loaded',
            device: null,
            dtype: null,
            cached: null,
            error: message,
          }));
          scheduleLLMIdleUnload();
          return;
        }
        const finalSpeedMeta = computeSpeedMeta();
        setMessages((prev) => prev.map((item) =>
          item.id === botId
            ? {
                ...item,
                text: (item.text + remainingTokens) || `${LLM_ERROR_PREFIX} ${message}`,
                isError: true,
                isStreaming: false,
                ...finalSpeedMeta,
              }
            : item
        ));
        activeBotIdRef.current = null;
        setIsStreaming(false);
        setLLMState((current: LLMRuntimeState) => ({ ...current, status: 'error', error: message }));
        scheduleLLMIdleUnload();
      } finally {
        if (streamFlushRef?.current === flushStream) streamFlushRef.current = null;
        if (streamRafCancelRef?.current === cancelPendingTokenFlush) streamRafCancelRef.current = null;
      }
    }, startDelayMs);
  };

  return { handleSendMessage, handleClearHistory };
}

export function useChatConversation({
  llmState,
  llmClientRef,
  invalidateLLMGeneration,
  clearLLMIdleUnload,
  stopLLMGeneration,
  scheduleLLMIdleUnload,
}: UseChatConversationDeps) {
  const [messages, setMessages] = useState<ChatMessage[]>(() => loadChatHistory());
  const [isTyping, setIsTyping] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const thinkingTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const streamingTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const streamingRafRef = useRef<number | null>(null);
  const activeBotIdRef = useRef<string | null>(null);
  const streamFlushRef = useRef<(() => void) | null>(null);
  const streamRafCancelRef = useRef<(() => void) | null>(null);
  const conversationTurnRef = useRef(0);

  const beginConversationTurn = useCallback(() => {
    conversationTurnRef.current += 1;
    return conversationTurnRef.current;
  }, []);

  const isCurrentConversationTurn = useCallback(
    (turnId: number) => turnId === conversationTurnRef.current,
    []
  );

  const clearAllTimers = useCallback(() => {
    if (thinkingTimerRef.current) {
      clearTimeout(thinkingTimerRef.current);
      thinkingTimerRef.current = null;
    }
    if (streamingTimerRef.current) {
      clearInterval(streamingTimerRef.current);
      streamingTimerRef.current = null;
    }
    if (streamingRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(streamingRafRef.current);
      streamingRafRef.current = null;
    }
    if (streamRafCancelRef.current) {
      streamRafCancelRef.current();
      streamRafCancelRef.current = null;
    }
  }, []);

  useEffect(() => () => clearAllTimers(), [clearAllTimers]);

  useEffect(() => {
    if (isStreaming) return;
    if (messages.length === 0) {
      clearChatHistory();
      return;
    }
    saveChatHistory(messages);
  }, [messages, isStreaming]);

  const llmStatusRef = useRef(llmState.status);
  llmStatusRef.current = llmState.status;

  const stopStreamingCleanly = useCallback(() => {
    beginConversationTurn();
    clearAllTimers();
    invalidateLLMGeneration();
    clearLLMIdleUnload();
    streamFlushRef.current?.();
    streamFlushRef.current = null;
    const status = llmStatusRef.current;
    if (llmClientRef.current && ['loaded', 'generating', 'error'].includes(status)) {
      if (status === 'generating') stopLLMGeneration();
      scheduleLLMIdleUnload();
    }
    const activeId = activeBotIdRef.current;
    if (activeId) {
      setMessages((previous) => previous.map((message) =>
        message.id === activeId ? { ...message, isStreaming: false, stopped: true } : message
      ));
      activeBotIdRef.current = null;
    }
    setIsTyping(false);
    setIsStreaming(false);
  }, [
    beginConversationTurn,
    clearAllTimers,
    clearLLMIdleUnload,
    invalidateLLMGeneration,
    llmClientRef,
    scheduleLLMIdleUnload,
    stopLLMGeneration,
  ]);

  const startTypewriterReply = useCallback((fullText: string, metadata: Record<string, unknown> = {}) => {
    const botId = createMessageId('bot');
    const timestamp = formatMessageTime(new Date());
    activeBotIdRef.current = botId;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    if (prefersReducedMotion) {
      setMessages((previous) => [
        ...previous,
        { id: botId, sender: 'bot', text: fullText, time: timestamp, isStreaming: false, ...metadata },
      ]);
      activeBotIdRef.current = null;
      setIsTyping(false);
      setIsStreaming(false);
      return;
    }

    setIsTyping(false);
    setIsStreaming(true);

    const streamStep = Math.max(2, Math.ceil(fullText.length / 55));
    let cursor = getSurrogateSafeSliceIndex(
      fullText,
      getNextStreamIndex(fullText.length, 0, streamStep),
    );
    setMessages((previous) => [
      ...previous,
      {
        id: botId,
        sender: 'bot',
        text: fullText.slice(0, cursor),
        time: timestamp,
        isStreaming: cursor < fullText.length,
        ...metadata,
      },
    ]);

    if (cursor >= fullText.length) {
      activeBotIdRef.current = null;
      setIsStreaming(false);
      return;
    }

    const advanceFrame = (stepChars: number) => {
      cursor = getSurrogateSafeSliceIndex(
        fullText,
        getNextStreamIndex(fullText.length, cursor, stepChars),
      );
      const done = cursor >= fullText.length;
      setMessages((previous) => previous.map((message) =>
        message.id === botId
          ? {
              ...message,
              text: fullText.slice(0, cursor),
              isStreaming: !done,
            }
          : message
      ));
      if (done) {
        clearAllTimers();
        activeBotIdRef.current = null;
        setIsStreaming(false);
      }
      return done;
    };

    if (typeof requestAnimationFrame === 'function') {
      let lastTick = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const charsPerMs = Math.max(0.18, fullText.length / 900);
      const tick = (now: number) => {
        if (activeBotIdRef.current !== botId) return;
        const deltaMs = Math.max(12, Math.min(48, (now || Date.now()) - lastTick));
        lastTick = now || Date.now();
        const stepChars = Math.max(2, Math.round(charsPerMs * deltaMs));
        if (!advanceFrame(stepChars)) {
          streamingRafRef.current = requestAnimationFrame(tick);
        }
      };
      streamingRafRef.current = requestAnimationFrame(tick);
      return;
    }

    streamingTimerRef.current = setInterval(() => {
      advanceFrame(streamStep);
    }, 16);
  }, [clearAllTimers]);

  const appendBotReply = useCallback((text: string) => {
    setMessages((previous) => [
      ...previous,
      {
        id: createMessageId('bot'),
        sender: 'bot',
        text,
        time: formatMessageTime(new Date()),
        isStreaming: false,
      },
    ]);
  }, []);

  const clearConversation = useCallback(() => {
    clearChatHistory();
    setMessages([]);
  }, []);

  return {
    messages,
    setMessages,
    isTyping,
    setIsTyping,
    isStreaming,
    setIsStreaming,
    thinkingTimerRef,
    activeBotIdRef,
    streamFlushRef,
    streamRafCancelRef,
    clearAllTimers,
    stopStreamingCleanly,
    startTypewriterReply,
    appendBotReply,
    clearConversation,
    beginConversationTurn,
    isCurrentConversationTurn,
  };
}

// ---- App bootstrap and model runtime hooks (merged from runtimeHooks.js) ----

const DEFAULT_STEP_TIMEOUT_MS = 120_000;
const BOOTSTRAP_ABORT_MESSAGE = 'Tác vụ khởi tạo Demi đã bị hủy.';

let bootstrapOperationDrain: Promise<void> = Promise.resolve();

function registerBootstrapOperationDrain(operation: Promise<unknown>) {
  bootstrapOperationDrain = Promise.all([
    bootstrapOperationDrain,
    operation.then(() => undefined, () => undefined),
  ]).then(() => undefined);
}

function waitForBootstrapOperationDrain(signal?: AbortSignal): Promise<void> {
  if (!signal) return bootstrapOperationDrain;
  if (signal.aborted) return Promise.reject(createAbortError(BOOTSTRAP_ABORT_MESSAGE));

  return new Promise((resolve, reject) => {
    const onAbort = () => {
      cleanup();
      reject(createAbortError(BOOTSTRAP_ABORT_MESSAGE));
    };
    const cleanup = () => signal.removeEventListener('abort', onAbort);
    signal.addEventListener('abort', onAbort, { once: true });
    bootstrapOperationDrain.then(() => {
      cleanup();
      resolve();
    });
  });
}

function throwIfAborted(signal?: AbortSignal) {
  if (signal?.aborted) throw createAbortError(BOOTSTRAP_ABORT_MESSAGE);
}

/**
 * Timeout hoặc abort dừng chuỗi khởi tạo; thao tác lưu trữ đang chạy
 * không thể bị hủy an toàn và phải tự hoàn tất trước khi được giải phóng.
 */
async function runStep<T>(
  name: string,
  label: string,
  operation: (signal: AbortSignal) => T | Promise<T>,
  onProgress: (progress: BootstrapProgress) => void,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<T> {
  throwIfAborted(signal);
  const reportProgress = (progress: BootstrapProgress) => {
    try {
      onProgress(progress);
    } catch (error) {
      console.warn('Demi: không thể cập nhật tiến độ bootstrap.', error);
    }
  };

  const stepController = new AbortController();
  const { signal: stepSignal } = stepController;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let resolveAbort: () => void = () => {};
  const abortPromise = new Promise<void>((resolve) => {
    resolveAbort = () => resolve();
  });
  abortPromise.catch(() => undefined);

  const abortFromParent = () => {
    resolveAbort();
    stepController.abort();
  };

  signal?.addEventListener('abort', abortFromParent, { once: true });
  if (signal?.aborted) abortFromParent();
  reportProgress({ name, label, status: 'running' });

  const operationPromise = Promise.resolve().then(() => {
    throwIfAborted(stepSignal);
    return operation(stepSignal);
  });
  operationPromise.catch(() => undefined);

  const timeoutPromise = new Promise<void>((resolve) => {
    timer = setTimeout(() => {
      resolve();
      // Hủy signal của bước để các đoạn code sau await không tiếp tục ghi dữ liệu.
      stepController.abort();
    }, timeoutMs);
  });
  timeoutPromise.catch(() => undefined);

  try {
    const outcome = await Promise.race([
      operationPromise.then(
        (value) => ({ kind: 'ok', value }),
        (error) => ({ kind: 'error', error })
      ),
      timeoutPromise.then(() => ({ kind: 'timeout' })),
      abortPromise.then(() => ({ kind: 'abort' })),
    ]) as { kind: string; value?: unknown; error?: unknown };

    if (outcome.kind === 'ok') {
      reportProgress({ name, label, status: 'complete' });
      return outcome.value as T;
    }

    let error: Error;
    if (outcome.kind === 'timeout') {
      error = new Error('Quá thời gian khi thực hiện bước: ' + label + '.');
      error.name = 'TimeoutError';
    } else if (outcome.kind === 'abort') {
      error = createAbortError(BOOTSTRAP_ABORT_MESSAGE);
    } else {
      error = outcome.error as Error;
    }

    const interrupted = outcome.kind === 'abort' ||
      outcome.kind === 'timeout' ||
      error?.name === 'AbortError' ||
      error?.name === 'TimeoutError';

    if (interrupted) {
      stepController.abort();
      // Return the timeout/abort to the UI immediately, but keep a drain lock so
      // a later bootstrap attempt cannot overlap a storage operation still in flight.
      registerBootstrapOperationDrain(operationPromise);
      if (name !== 'environment') {
        recycleKnowledgeWorker(new Error(`Bootstrap step "${name}" was interrupted; recycling the shared worker to release pending RPCs.`));
      }
    }

    reportProgress({
      name,
      label,
      status: error?.name === 'AbortError' ? 'cancelled' : 'error',
    });
    throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', abortFromParent);
  }
}

export async function initializeDemi(options: BootstrapOptions) {
  const {
    knowledgeData,
    baseDataSignature,
    searchClient,
    onProgress = () => {},
    timeoutMs = DEFAULT_STEP_TIMEOUT_MS,
    signal,
  } = options;
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1) {
    throw new RangeError('Thời hạn khởi tạo phải là số nguyên dương.');
  }
  if (!knowledgeData || !Array.isArray(knowledgeData.qaData)) {
    throw new TypeError('Dữ liệu kiến thức đóng gói không hợp lệ.');
  }
  if (!searchClient || typeof searchClient.searchDetailed !== 'function') {
    throw new TypeError('Knowledge Search client chưa được khởi tạo.');
  }

  await runStep(
    'environment',
    'Kiểm tra môi trường trình duyệt',
    () => {
      if (typeof window === 'undefined') {
        throw new Error('Demi cần chạy trong trình duyệt.');
      }
    },
    onProgress,
    timeoutMs,
    signal
  );

  await runStep(
    'database',
    'Mở cơ sở dữ liệu kiến thức',
    () => openKnowledgeDatabase(),
    onProgress,
    timeoutMs,
    signal
  );

  let generationRolledBack = false;
  await runStep(
    'generation-verify',
    'Kiểm tra toàn vẹn generation đang hoạt động',
    async (stepSignal) => {
      const status = await getGenerationCutoverStatus({ verifyChecksum: false });
      throwIfAborted(stepSignal);

      // Chỉ xét rollback khi thực sự có generation đang active.
      // Nếu chưa có pointer (lần chạy đầu / DB mới), activeHealth là null
      // nhưng đó KHÔNG phải lỗi — bỏ qua để không gọi rollback vô ích.
      if (!status.pointer?.generationId) {
        return;
      }

      if (status.activeHealth?.ok) {
        return;
      }

      console.warn(
        'Demi: generation đang hoạt động gặp lỗi toàn vẹn; đang tự động khôi phục.',
        status.activeHealth?.reason,
      );

      try {
        await rollbackActiveGeneration();
        generationRolledBack = true;
      } catch (rollbackError) {
        // Không có generation dự phòng hoặc rollback thất bại:
        // log cảnh báo nhưng KHÔNG throw, để bootstrap tiếp tục.
        console.warn(
          'Demi: không thể rollback generation; tiếp tục với generation hiện tại.',
          rollbackError,
        );
        onProgress({
          name: 'generation-verify',
          label: 'Không thể rollback generation; tiếp tục với dữ liệu hiện tại',
          status: 'warning',
        });
      }
    },
    onProgress,
    timeoutMs,
    signal
  );

  await runStep(
    'repositories',
    'Đồng bộ kho gốc và dọn bộ nhớ cục bộ cũ',
    async (stepSignal) => {
      purgeDeprecatedKnowledgeLocalStorage();
      const existingSignature = generationRolledBack
        ? null
        : await getKnowledgeMetadata('bundled-signature');
      throwIfAborted(stepSignal);
      if (!existingSignature || existingSignature !== baseDataSignature) {
        await replaceKnowledgeSource('bundled', knowledgeData.qaData);
        throwIfAborted(stepSignal);
        if (baseDataSignature) {
          await setKnowledgeMetadata('bundled-signature', baseDataSignature);
          throwIfAborted(stepSignal);
        }
      }

      await Promise.all([
        getCustomKnowledgeCount(),
        getLearnedKnowledgeCount(),
      ]);
    },
    onProgress,
    timeoutMs,
    signal
  );

  await runStep(
    'search-index',
    'Khởi tạo chỉ mục tìm kiếm',
    async (stepSignal) => {
      await searchClient.syncFlatIndex({ signal: stepSignal, timeoutMs });
      throwIfAborted(stepSignal);
    },
    onProgress,
    timeoutMs,
    signal
  );

  try {
    await runStep(
      'recovery',
      'Dọn các phiên khôi phục bị gián đoạn',
      () => cleanupIncompleteKnowledgeRestores(),
      onProgress,
      timeoutMs,
      signal
    );
  } catch (error) {
    if (signal?.aborted || (error as { name?: string } | null)?.name === 'TimeoutError') throw error;
    console.warn('Demi: không dọn được phiên restore cũ; dữ liệu đang hoạt động vẫn được giữ nguyên.', error);
    onProgress({
      name: 'recovery',
      label: 'Dọn các phiên khôi phục bị gián đoạn',
      status: 'warning',
    });
  }

  onProgress({
    name: 'search-worker',
    label: 'Khởi tạo client tìm kiếm; worker sẽ chạy khi cần',
    status: 'complete',
  });

  const [learnedPage, learnedTotal, reviewProposals] = await runStep(
    'local-state',
    'Đọc kiến thức và đề xuất rà soát',
    () => Promise.all([
      getLearnedKnowledgePage({ limit: 50 }),
      getLearnedKnowledgeCount(),
      getPendingLearnedKnowledgeReviews(),
    ]),
    onProgress,
    timeoutMs,
    signal
  );

  let embeddingMetadata: unknown;
  try {
    embeddingMetadata = await runStep(
      'embedding-metadata',
      'Đọc metadata embedding tùy chọn',
      () => getKnowledgeMetadata('pretrained-embedding-v1'),
      onProgress,
      timeoutMs,
      signal
    );
  } catch (error) {
    if (signal?.aborted || (error as { name?: string } | null)?.name === 'TimeoutError') throw error;
    console.warn('Demi: không đọc được metadata embedding; tìm kiếm từ khóa vẫn khả dụng.', error);
    onProgress({
      name: 'embedding-metadata',
      label: 'Metadata embedding không khả dụng; tiếp tục với tìm kiếm ngoại tuyến',
      status: 'warning',
    });
  }

  return {
    databaseVersion: SQLITE_SCHEMA_VERSION,
    learnedRecords: learnedPage.records,
    learnedTotal,
    reviewProposals,
    embeddingMetadata,
  };
}

export function useDemiBootstrap({
  knowledgeData,
  baseDataSignature,
  searchClientRef,
  indexReadyRef,
  onInitialized,
  onFailure,
}: UseDemiBootstrapOptions) {
  const [bootstrapProgressState, setBootstrapProgressState] = useState<BootstrapProgressState | null>(null);
  const [externalDataLoading, setExternalDataLoading] = useState(false);
  const [bootstrapAttempt, setBootstrapAttempt] = useState(0);
  const activeBootstrapPromiseRef = useRef<Promise<unknown>>(Promise.resolve());

  const knowledgeDataRef = useRef(knowledgeData);
  knowledgeDataRef.current = knowledgeData;

  // Mỗi bộ đầu vào có một identity riêng để render đầu tiên đã phản ánh trạng thái
  // loading/error chính xác, không cần setState đồng bộ bên trong useEffect.
  const bootstrapKey = useMemo(() => `${baseDataSignature}::${bootstrapAttempt}`, [baseDataSignature, bootstrapAttempt]);
  const currentBootstrapState = bootstrapProgressState?.key === bootstrapKey
    ? bootstrapProgressState
    : { status: 'loading', progress: null, error: '' };

  const isDataLoading = currentBootstrapState.status === 'loading' || externalDataLoading;
  const bootstrapProgress = currentBootstrapState.progress;
  const dataLoadError = currentBootstrapState.error;

  // App cũng dùng setter này cho các thao tác nhập kho kiến thức ngoài bootstrap.
  const setIsDataLoading = useCallback((nextValue: boolean | ((current: boolean) => unknown)) => {
    setExternalDataLoading((currentValue) => (
      typeof nextValue === 'function'
        ? Boolean(nextValue(currentValue))
        : Boolean(nextValue)
    ));
  }, []);

  // Dùng useRef để lưu callback mới nhất, tránh việc useEffect chạy lại do callback thay đổi
  const onInitializedRef = useRef(onInitialized);
  const onFailureRef = useRef(onFailure);

  useEffect(() => {
    onInitializedRef.current = onInitialized;
    onFailureRef.current = onFailure;
  }, [onInitialized, onFailure]);

  useEffect(() => {
    const abortController = new AbortController();
    const { signal } = abortController;
    let cancelled = false;
    let disposed = false;

    const searchClient = createKnowledgeSearchClient();
    const disposeClient = () => {
      if (disposed) return;
      disposed = true;

      if (searchClient && typeof searchClient.dispose === 'function') {
        try {
          searchClient.dispose();
        } catch (disposeError) {
          console.warn('Demi: không thể giải phóng search worker.', disposeError);
        }
      }
    };

    searchClientRef.current = searchClient;

    const runBootstrap = activeBootstrapPromiseRef.current
      .catch(() => undefined)
      .then(async () => {
        if (cancelled || signal.aborted) return null;
        await waitForBootstrapOperationDrain(signal);
        if (cancelled || signal.aborted) return null;
        return initializeDemi({
          knowledgeData: knowledgeDataRef.current,
          baseDataSignature,
          searchClient,
          signal, // Truyền signal vào
          onProgress: (progress) => {
            if (!cancelled && !signal.aborted) {
              const searchIndexReady = progress.name === 'search-index' &&
                progress.status === 'complete';
              setBootstrapProgressState((previous) => ({
                key: bootstrapKey,
                status: searchIndexReady
                  ? 'ready'
                  : previous?.key === bootstrapKey
                    ? previous.status
                    : 'loading',
                progress,
                error: previous?.key === bootstrapKey ? previous.error : '',
              }));
              if (searchIndexReady) indexReadyRef.current = true;
            }
          },
        });
      });

    activeBootstrapPromiseRef.current = runBootstrap;

    runBootstrap
      .then((result) => {
        if (cancelled || signal.aborted || !result) return;
        onInitializedRef.current(result);
        setBootstrapProgressState((previous) => ({
          key: bootstrapKey,
          status: 'ready',
          progress: previous?.key === bootstrapKey ? previous.progress : null,
          error: '',
        }));
        indexReadyRef.current = true;
      })
      .catch((error) => {
        if (cancelled || signal.aborted || isSearchClientDisposedError(error)) return;

        indexReadyRef.current = false;
        if (searchClientRef.current === searchClient) {
          searchClientRef.current = null;
        }
        disposeClient();

        console.warn('Demi: kho kiến thức chưa sẵn sàng. Chỉ sử dụng dữ liệu gốc đã đóng gói; không nạp kho cá nhân vào RAM.', error);

        onFailureRef.current(error);

        // Cải thiện thông báo lỗi
        let errorMessage = 'Không thể khởi tạo kho dữ liệu cục bộ.';
        if (error instanceof Error) {
          if (error.name === 'SecurityError') {
            errorMessage = 'Trình duyệt đang chặn bộ nhớ cục bộ (có thể do chế độ ẩn danh). Vui lòng tắt ẩn danh để lưu dữ liệu.';
          } else {
            errorMessage = error.message;
          }
        }
        setBootstrapProgressState((previous) => ({
          key: bootstrapKey,
          status: 'error',
          progress: previous?.key === bootstrapKey ? previous.progress : null,
          error: errorMessage,
        }));
      });

    return () => {
      cancelled = true;
      abortController.abort(); // Hủy tác vụ khi unmount hoặc re-run
      indexReadyRef.current = false;

      // Đảm bảo dispose an toàn
      disposeClient();
      if (searchClientRef.current === searchClient) {
        searchClientRef.current = null;
      }
    };
    // Loại bỏ onInitialized, onFailure khỏi dependency array vì đã dùng ref
  }, [baseDataSignature, bootstrapKey, indexReadyRef, searchClientRef]);

  const retryBootstrap = useCallback(() => {
    setExternalDataLoading(false);
    setBootstrapAttempt((attempt) => attempt + 1);
  }, []);

  return {
    isDataLoading,
    setIsDataLoading,
    bootstrapProgress,
    dataLoadError,
    retryBootstrap,
  };
}


const EMBEDDING_BUSY_STATES = [
  'downloading',
  'indexing',
  'removing',
];

const LLM_BUSY_STATES = [
  'loading',
  'generating',
  'removing',
];

export function useModelRuntime({ searchClientRef }: { searchClientRef: { current: SearchClientLike | null } }) {
  const [embeddingState, setEmbeddingState] = useState<EmbeddingRuntimeState>({
    status: 'not-installed',
    progress: null,
    error: '',
  });

  const [llmState, setLLMState] = useState<LLMRuntimeState>({
    status: 'not-loaded',
    progress: null,
    error: '',
    modelId: DEFAULT_LLM_MODEL_ID,
    device: null,
    dtype: null,
    cached: null,
  });

  const llmClientRef = useRef<LLMClientLike | null>(null);
  const ownedSearchClientRef = useRef<SearchClientLike | null>(null);

  const llmIdleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const llmOpSeqRef = useRef(0);
  const embeddingOpSeqRef = useRef(0);

  const generationRef = useRef(0);

  const llmStatusRef = useRef(llmState.status);
  const embeddingStatusRef = useRef(embeddingState.status);

  const mountedRef = useRef(false);

  llmStatusRef.current = llmState.status;
  embeddingStatusRef.current = embeddingState.status;

  // ============================================
  // CLIENT INITIALIZATION AND CLEANUP
  // ============================================

  useEffect(() => {
    mountedRef.current = true;

    const client = createLLMClient({
      onRuntimeChanged: ({ device, dtype }) => {
        if (!mountedRef.current) return;

        setLLMState((current: LLMRuntimeState) => {
          if (
            ['not-loaded', 'removing'].includes(
              current.status
            )
          ) {
            return current;
          }

          return {
            ...current,
            device: device as string | null,
            dtype: dtype as string | null,
          };
        });
      },
    });

    llmClientRef.current = client;

    return () => {
      mountedRef.current = false;

      llmOpSeqRef.current += 1;
      embeddingOpSeqRef.current += 1;
      generationRef.current += 1;

      if (llmIdleTimerRef.current) {
        clearTimeout(llmIdleTimerRef.current);
        llmIdleTimerRef.current = null;
      }

      llmClientRef.current = null;

      try {
        client.dispose();
      } catch (error) {
        console.warn(
          'Demi: không thể dispose LLM client.',
          error
        );
      }

      const ownedClient = ownedSearchClientRef.current;

      if (ownedClient) {
        ownedSearchClientRef.current = null;

        if (searchClientRef.current === ownedClient) {
          searchClientRef.current = null;
        }

        try {
          ownedClient.dispose();
        } catch (error) {
          console.warn(
            'Demi: không thể dispose Search Client.',
            error
          );
        }
      }
    };
  }, [searchClientRef]);

  // ============================================
  // LLM TIMER
  // ============================================

  const clearLLMIdleUnload = useCallback(() => {
    if (llmIdleTimerRef.current !== null) {
      clearTimeout(llmIdleTimerRef.current);
      llmIdleTimerRef.current = null;
    }
  }, []);

  const scheduleLLMIdleUnload = useCallback(() => {
    clearLLMIdleUnload();

    const scheduledSeq = llmOpSeqRef.current;

    llmIdleTimerRef.current = setTimeout(async () => {
      llmIdleTimerRef.current = null;

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== scheduledSeq ||
        llmStatusRef.current !== 'loaded'
      ) {
        return;
      }

      const client = llmClientRef.current;

      if (!client) return;

      const unloadSeq = ++llmOpSeqRef.current;

      try {
        await client.unload();

        if (
          !mountedRef.current ||
          llmOpSeqRef.current !== unloadSeq
        ) {
          return;
        }

        setLLMState((current: LLMRuntimeState) => {
          if (current.status !== 'loaded') {
            return current;
          }

          return {
            ...current,
            status: 'not-loaded',
            progress: null,
          };
        });
      } catch (error) {
        if (
          mountedRef.current &&
          llmOpSeqRef.current === unloadSeq
        ) {
          console.warn(
            'Demi: không thể tự giải phóng bộ nhớ mô hình.',
            error
          );
        }
      }
    }, LLM_IDLE_UNLOAD_MS);
  }, [clearLLMIdleUnload]);

  // ============================================
  // GENERATION CONTROL
  // ============================================

  const beginLLMGeneration = useCallback(() => {
    generationRef.current += 1;

    return generationRef.current;
  }, []);

  const invalidateLLMGeneration = useCallback(() => {
    generationRef.current += 1;
  }, []);

  const isCurrentLLMGeneration = useCallback(
    (generation: number) => {
      return generation === generationRef.current;
    },
    []
  );

  const stopLLMGeneration = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      llmStatusRef.current !== 'generating'
    ) {
      return;
    }

    try {
      await client.stop();
    } catch (error) {
      console.warn(
        'Demi: không thể dừng generation.',
        error
      );
    } finally {
      if (mountedRef.current) {
        setLLMState((current: LLMRuntimeState) => {
          if (current.status !== 'generating') {
            return current;
          }

          return {
            ...current,
            status: 'loaded',
            progress: null,
          };
        });
      }
    }
  }, []);

  // ============================================
  // ERROR HANDLERS
  // ============================================

  const setLLMError = useCallback((error: unknown, fallback: string) => {
    if (!mountedRef.current) return;

    setLLMState((current: LLMRuntimeState) => ({
      ...current,
      status: 'error',
      progress: null,
      error: formatErrorMessage(error, fallback),
    }));
  }, []);

  const setEmbeddingError = useCallback(
    (error: unknown, fallback: string) => {
      if (!mountedRef.current) return;

      setEmbeddingState((current) => ({
        ...current,
        status: 'error',
        progress: null,
        error: formatErrorMessage(error, fallback),
      }));
    },
    []
  );

  // ============================================
  // LLM LOAD
  // ============================================

  const loadLLM = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      LLM_BUSY_STATES.includes(llmStatusRef.current)
    ) {
      return;
    }

    clearLLMIdleUnload();

    const opSeq = ++llmOpSeqRef.current;

    setLLMState((current: LLMRuntimeState) => ({
      ...current,
      status: 'loading',
      progress: null,
      error: '',
    }));

    try {
      const result = await client.load(
        DEFAULT_LLM_MODEL,
        {
          onProgress: (progress: unknown) => {
            if (
              !mountedRef.current ||
              llmOpSeqRef.current !== opSeq
            ) {
              return;
            }

            setLLMState((current: LLMRuntimeState) => ({
              ...current,
              status: 'loading',
              progress: progress as LLMRuntimeState['progress'],
              error: '',
            }));
          },
        }
      ) as { modelId: string; device: string | null; dtype: string | null; cached: boolean | null };

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMState({
        status: 'loaded',
        progress: null,
        error: '',
        modelId: result.modelId,
        device: result.device,
        dtype: result.dtype,
        cached: result.cached,
      });

      scheduleLLMIdleUnload();
    } catch (error) {
      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMError(
        error,
        'Không thể nạp mô hình AI.'
      );
    }
  }, [
    clearLLMIdleUnload,
    scheduleLLMIdleUnload,
    setLLMError,
  ]);

  // ============================================
  // LLM UNLOAD
  // ============================================

  const unloadLLM = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      ['loading', 'removing'].includes(
        llmStatusRef.current
      )
    ) {
      return;
    }

    clearLLMIdleUnload();
    invalidateLLMGeneration();

    const opSeq = ++llmOpSeqRef.current;

    try {
      await client.unload();

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMState((current: LLMRuntimeState) => ({
        ...current,
        status: 'not-loaded',
        progress: null,
        error: '',
      }));
    } catch (error) {
      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMError(
        error,
        'Không thể giải phóng mô hình.'
      );
    }
  }, [
    clearLLMIdleUnload,
    invalidateLLMGeneration,
    setLLMError,
  ]);

  // ============================================
  // LLM REMOVE
  // ============================================

  const removeLLM = useCallback(async () => {
    const client = llmClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      llmStatusRef.current === 'removing'
    ) {
      return;
    }

    clearLLMIdleUnload();
    invalidateLLMGeneration();

    const opSeq = ++llmOpSeqRef.current;

    setLLMState((current: LLMRuntimeState) => ({
      ...current,
      status: 'removing',
      error: '',
      progress: null,
    }));

    try {
      await client.unload();

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      await client.removeCache(DEFAULT_LLM_MODEL);

      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMState({
        status: 'not-loaded',
        progress: null,
        error: '',
        modelId: DEFAULT_LLM_MODEL_ID,
        device: null,
        dtype: null,
        cached: null,
      });
    } catch (error) {
      if (
        !mountedRef.current ||
        llmOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setLLMError(
        error,
        'Không thể gỡ dữ liệu mô hình.'
      );
    }
  }, [
    clearLLMIdleUnload,
    invalidateLLMGeneration,
    setLLMError,
  ]);

  // ============================================
  // EMBEDDING INSTALL
  // ============================================

  const installEmbeddingModel = useCallback(async () => {
    const client = searchClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      EMBEDDING_BUSY_STATES.includes(
        embeddingStatusRef.current
      )
    ) {
      return;
    }

    const opSeq = ++embeddingOpSeqRef.current;

    setEmbeddingState({
      status: 'downloading',
      progress: null,
      error: '',
    });

    try {
      const result = await client.installEmbeddingModel(
        (progress: unknown) => {
          if (
            !mountedRef.current ||
            embeddingOpSeqRef.current !== opSeq
          ) {
            return;
          }

          setEmbeddingState({
            status:
              (progress as { stage?: unknown } | null)?.stage === 'index'
                ? 'indexing'
                : 'downloading',
            progress: progress as EmbeddingRuntimeState['progress'],
            error: '',
          });
        }
      ) as { index?: { processed?: unknown; total?: unknown } | null } | null;

      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setEmbeddingState({
        status: 'ready',
        progress: {
          stage: 'complete',
          processed:
            Number(result?.index?.processed) || 0,
          total:
            Number(result?.index?.total) || 0,
        },
        error: '',
      });
    } catch (error) {
      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setEmbeddingError(
        error,
        'Không thể cài đặt mô hình embedding.'
      );
    }
  }, [
    searchClientRef,
    setEmbeddingError,
  ]);

  // ============================================
  // EMBEDDING REMOVE
  // ============================================

  const removeEmbeddingModel = useCallback(async () => {
    const client = searchClientRef.current;

    if (
      !client ||
      !mountedRef.current ||
      EMBEDDING_BUSY_STATES.includes(
        embeddingStatusRef.current
      )
    ) {
      return;
    }

    const opSeq = ++embeddingOpSeqRef.current;

    setEmbeddingState({
      status: 'removing',
      progress: null,
      error: '',
    });

    let removed = false;

    try {
      await client.removeEmbeddingModel(
        (progress: unknown) => {
          if (
            !mountedRef.current ||
            embeddingOpSeqRef.current !== opSeq
          ) {
            return;
          }

          setEmbeddingState({
            status: 'removing',
            progress: progress as EmbeddingRuntimeState['progress'],
            error: '',
          });
        }
      );

      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      removed = true;

      setEmbeddingState({
        status: 'not-installed',
        progress: null,
        error: '',
      });
    } catch (error) {
      if (
        !mountedRef.current ||
        embeddingOpSeqRef.current !== opSeq
      ) {
        return;
      }

      setEmbeddingError(
        error,
        'Không thể gỡ mô hình embedding.'
      );
    } finally {
      if (
        removed &&
        mountedRef.current &&
        embeddingOpSeqRef.current === opSeq
      ) {
        // Only dispose clients owned by this hook.
        if (ownedSearchClientRef.current === client) {
          ownedSearchClientRef.current = null;

          if (searchClientRef.current === client) {
            searchClientRef.current = null;
          }

          try {
            client.dispose();
          } catch (error) {
            console.warn(
              'Demi: không thể dispose Search Client.',
              error
            );
          }

          // Create a replacement only while mounted.
          const replacement = createKnowledgeSearchClient();

          ownedSearchClientRef.current = replacement;
          searchClientRef.current = replacement;
        }
      }
    }
  }, [
    searchClientRef,
    setEmbeddingError,
  ]);

  // ============================================
  // RETURN API
  // ============================================

  return {
    embeddingState,
    setEmbeddingState,

    llmState,
    llmStatusRef,
    setLLMState,

    llmClientRef,

    scheduleLLMIdleUnload,
    clearLLMIdleUnload,

    beginLLMGeneration,
    invalidateLLMGeneration,
    isCurrentLLMGeneration,
    stopLLMGeneration,

    loadLLM,
    unloadLLM,
    removeLLM,

    installEmbeddingModel,
    removeEmbeddingModel,
  };
}

