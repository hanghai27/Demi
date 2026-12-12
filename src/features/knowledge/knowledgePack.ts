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
} from './../../infrastructure/database/knowledgeDatabase.ts';
import {
  createKnowledgeExportReportAsync,
  downloadJsonFileAsync,
  getKnowledgeOverrides,
  parseKnowledgeFile,
  resolveKnowledgeExportConflicts,
} from './../../utils/chatStorage.ts';
import {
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
} from './../../utils/textNormalization.ts';
import type { GenerationKnowledgeRecord } from './../../infrastructure/database/generationIndexing.ts';
import type { KnowledgeExportReport } from './../../utils/chatStorage.ts';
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

export type ExportProgressInfo = {
  stage?: string;
  processed?: number;
  total?: number;
  label?: string;
};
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
export const MAX_KNOWLEDGE_PACK_BYTES = 32 * 1024 * 1024;
const MAX_KNOWLEDGE_PACK_RECORDS = 20000;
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
    throw new Error(`Gói vượt giới hạn ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MB.`);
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

interface FlatKnowledgeRecordInput {
  id: string;
  question: string;
  answer: string;
}

function flatKnowledgeRecordParts(record: UnknownRecord): FlatKnowledgeRecordInput {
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
  get(index: number): FlatKnowledgeRecordInput {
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
  getById(id: string): FlatKnowledgeRecordInput | null {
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

/** Parses and validates a flat buffer, returning the O(1) reader. */
export function parseFlatKnowledgeBuffer(buffer: ArrayBuffer | Uint8Array): FlatKnowledgeBufferReader {
  const arrayBuffer = buffer instanceof Uint8Array
    ? buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength) as ArrayBuffer
    : buffer;
  return new FlatKnowledgeBufferReader(arrayBuffer);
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

async function readOpfsFlatPack(name: string): Promise<ArrayBuffer | null> {
  const getDirectory = (navigator as { storage?: { getDirectory?: () => Promise<OpfsDirectoryHandleLike> } })
    .storage?.getDirectory;
  if (typeof getDirectory !== 'function') return null;
  try {
    const root = await getDirectory.call((navigator as { storage: { getDirectory: () => Promise<OpfsDirectoryHandleLike> } }).storage);
    const directory = await root.getDirectoryHandle(FLAT_PACK_OPFS_DIRECTORY);
    const handle = await directory.getFileHandle(name);
    const file = await handle.getFile();
    return await file.arrayBuffer();
  } catch {
    return null;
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

/** Loads a previously persisted flat buffer; returns null when absent/unavailable. */
export async function readPersistedFlatKnowledgeBuffer(name: string): Promise<ArrayBuffer | null> {
  if (typeof name !== 'string' || !FLAT_PACK_NAME_PATTERN.test(name)) return null;
  if (!flatPackStorageAvailable()) return null;
  try {
    if (typeof caches !== 'undefined') {
      const cache = await caches.open(FLAT_PACK_CACHE_NAME);
      const response = await cache.match(`/packs/${name}`);
      if (response) return await response.arrayBuffer();
    }
  } catch {
    // fall through to OPFS
  }
  return readOpfsFlatPack(name);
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
        'Tệp vượt quá giới hạn 32 MB.',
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
        `Tổng dung lượng gói vượt ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MB.`,
      );
      assertValidImportFile(
        dataFile,
        'Tệp manifest.json hoặc dữ liệu .jsonl đang rỗng.',
        `Tổng dung lượng gói vượt ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MB.`,
      );
      if (manifestFile.size + dataFile.size > MAX_KNOWLEDGE_PACK_BYTES) {
        throw new Error(`Tổng dung lượng gói vượt ${MAX_KNOWLEDGE_PACK_BYTES / 1024 / 1024} MB.`);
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
        `Thống kê Export\n- Bản ghi gốc: ${original}\n- Bản ghi đã học: ${learned}\n- Bản ghi mới: ${added}\n- Bản ghi trùng đã xử lý: ${duplicates}\n- Xung đột: ${conflicts}\n- Tổng sau hợp nhất: ${total}\n\nBạn muốn tiếp tục tải JSON?`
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
      await finalizeExportDownload(
        pending.verifiedData,
        'Đã xuất kho kiến thức Demi. Hãy kiểm tra nội dung trước khi cập nhật dự án.',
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
          validationError: 'Vui lòng chọn cách xử lý cho tất cả các mục xung đột trước khi tiếp tục.',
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
          ? `Đã xuất kho kiến thức Demi và đồng bộ xóa ${deletedCount} bản ghi/câu hỏi cũ theo quyết định của bạn.`
          : 'Đã xuất kho kiến thức Demi. Hãy kiểm tra nội dung trước khi cập nhật dự án.',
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
