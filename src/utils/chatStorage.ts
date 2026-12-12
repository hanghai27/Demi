import {
  prepareComparableText,
  scorePreparedPair,
} from './../engines/retrieval/chatbotEngine.ts';
import {
  KNOWLEDGE_RECORD_LIMITS,
  areQuestionsEquivalent,
  createAbortError,
  extractKeywords,
  getRecordDisplayQuestion,
  isSkipConflictResolution,
  isValidReviewProposal,
  isValidVersionRecord,
  normalizeRecordKeywords,
  normalizeRecordVerification,
  pickRecordVerification,
  sliceTextHeadSafe,
  stampVerifiedRecord,
  type UnknownRecord,
} from './textNormalization.ts';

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

interface ExportProgressInfo {
  stage: string;
  processed: number;
  total: number;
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

const SEMANTIC_DUPLICATE_THRESHOLD = 0.45;

function questionText(item: unknown) {
  const record = item as UnknownRecord | null | undefined;
  return [
    (typeof record?.question === 'string' ? record.question : ''),
    ...(Array.isArray(record?.keywords) ? record.keywords : []),
  ].join(' ');
}
export function semanticDuplicate(left: unknown, right: unknown) {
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

function yieldToMainThread() {
  return new Promise((resolve) => setTimeout(resolve, 0));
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

