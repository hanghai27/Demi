import { areQuestionsCompatible, areQuestionScopesEquivalent, calculateSimilarity, getQuestionDimensions, normalizeVietnamese } from './chatbotEngine.js';

export const CHAT_STORAGE_KEY = 'demi_atgt_chat_history_v1';
export const CUSTOM_KNOWLEDGE_KEY = 'demi_atgt_custom_knowledge_v1';
export const CUSTOM_KNOWLEDGE_BASE_KEY = 'demi_atgt_custom_knowledge_base_v1';

export const KNOWLEDGE_LIMITS = Object.freeze({
  // IndexedDB is authoritative; these limits validate legacy JSON imports/backups.
  // Keep them high enough to avoid silently rejecting large offline knowledge stores.
  maxFileEntries: 1000000,
  maxCustomEntries: 1000000,
  maxKeywordsPerEntry: 30,
  maxKeywordLength: 120,
  maxAnswerLength: 10000,
});

function resolveStorage(customStorage) {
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
  entries,
  maxEntries = KNOWLEDGE_LIMITS.maxFileEntries
) {
  if (!Array.isArray(entries) || entries.length > maxEntries) {
    throw new Error(`Kho dữ liệu phải có tối đa ${maxEntries} mục.`);
  }

  const ids = new Set();
  return entries.map((entry, index) => {
    const id = typeof entry?.id === 'string' ? entry.id.trim() : '';
    if (!entry || !id || id.length > 120 || ids.has(id)) {
      throw new Error(`Mục dữ liệu ${index + 1} có mã không hợp lệ hoặc bị trùng.`);
    }

    if (
      !Array.isArray(entry.keywords) ||
      entry.keywords.length === 0 ||
      entry.keywords.length > KNOWLEDGE_LIMITS.maxKeywordsPerEntry ||
      entry.keywords.some(
        (keyword) =>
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
    return { ...entry };
  });
}

function validateNamedEntries(entries, requiredFields, collectionName) {
  const ids = new Set();
  for (const [index, entry] of entries.entries()) {
    if (
      !entry ||
      typeof entry !== 'object' ||
      requiredFields.some(
        (field) =>
          typeof entry[field] !== 'string' || !entry[field].trim()
      )
    ) {
      throw new Error(
        `${collectionName} mục ${index + 1} không đúng cấu trúc.`
      );
    }

    if (ids.has(entry.id)) {
      throw new Error(`${collectionName} có mã bị trùng: "${entry.id}".`);
    }
    ids.add(entry.id);
  }
}

export function loadCustomKnowledge(customStorage, baseSignature, baseEntries = []) {
  const storage = resolveStorage(customStorage);
  if (!storage) return [];

  try {
    const raw = storage.getItem(CUSTOM_KNOWLEDGE_KEY);
    const entries = raw
      ? validateKnowledgeEntries(
          JSON.parse(raw),
          KNOWLEDGE_LIMITS.maxCustomEntries
        )
      : [];

    if (
      baseSignature !== undefined &&
      storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY) !== baseSignature
    ) {
      // A changed bundled dataset is not permission to discard user overrides.
      // Keep the imported records and only advance the base signature.
      storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, baseSignature);
    }

    return entries;
  } catch (error) {
    console.error('Không thể tải dữ liệu học cục bộ:', error);
    return [];
  }
}

export function saveCustomKnowledge(entries, customStorage, baseSignature) {
  const storage = resolveStorage(customStorage);
  if (!storage || !canReplaceStoredValue(
    storage,
    CUSTOM_KNOWLEDGE_KEY,
    (value) => validateKnowledgeEntries(value, KNOWLEDGE_LIMITS.maxCustomEntries),
  )) return false;

  let validated;
  try {
    validated = validateKnowledgeEntries(
      entries,
      KNOWLEDGE_LIMITS.maxCustomEntries
    );
  } catch {
    return false;
  }

  let previousKnowledge;
  let previousSignature;
  try {
    previousKnowledge = storage.getItem(CUSTOM_KNOWLEDGE_KEY);
    previousSignature = storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY);
  } catch {
    return false;
  }

  try {
    storage.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify(validated));
    if (baseSignature !== undefined && previousSignature !== baseSignature) {
      storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, baseSignature);
    }
    return true;
  } catch (error) {
    try {
      if (previousKnowledge === null) storage.removeItem(CUSTOM_KNOWLEDGE_KEY);
      else storage.setItem(CUSTOM_KNOWLEDGE_KEY, previousKnowledge);
      if (previousSignature === null) storage.removeItem(CUSTOM_KNOWLEDGE_BASE_KEY);
      else storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, previousSignature);
    } catch {
      // Best-effort rollback if browser storage is unavailable or full.
    }
    console.error('Không thể lưu dữ liệu học cục bộ:', error);
    return false;
  }
}

export function parseKnowledgeFile(jsonText) {
  let parsed;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    throw new Error('Tệp không phải JSON hợp lệ.');
  }

  const requiredKeys = ['suggestedQuestions', 'legalSources', 'qaData'];
  if (
    !parsed ||
    typeof parsed !== 'object' ||
    Array.isArray(parsed) ||
    !requiredKeys.every((key) =>
      Object.prototype.hasOwnProperty.call(parsed, key)
    ) ||
    !Array.isArray(parsed.suggestedQuestions) ||
    !Array.isArray(parsed.legalSources) ||
    !Array.isArray(parsed.qaData)
  ) {
    throw new Error(
      'Tệp cần có cùng cấu trúc với trafficSafetyData.json.'
    );
  }

  validateNamedEntries(
    parsed.suggestedQuestions,
    ['id', 'topic', 'question'],
    'Câu hỏi gợi ý'
  );
  validateNamedEntries(
    parsed.legalSources,
    ['id', 'title', 'url', 'effectiveDate'],
    'Nguồn pháp lý'
  );

  for (const [index, source] of parsed.legalSources.entries()) {
    if (!/^https?:\/\//i.test(source.url)) {
      throw new Error(`Nguồn pháp lý mục ${index + 1} cần URL HTTP(S) hợp lệ.`);
    }
    if (!/^\d{4}-\d{2}-\d{2}$/.test(source.effectiveDate) ||
      Number.isNaN(Date.parse(source.effectiveDate))) {
      throw new Error(`Nguồn pháp lý mục ${index + 1} có ngày hiệu lực không hợp lệ.`);
    }
  }

  return {
    ...parsed,
    qaData: validateKnowledgeEntries(parsed.qaData),
  };
}

export function parseKnowledgeImport(jsonText) {
  return parseKnowledgeFile(jsonText).qaData;
}

export function mergeKnowledgeEntries(currentEntries, incomingEntries) {
  const merged = new Map(
    validateKnowledgeEntries(currentEntries).map((entry) => [entry.id, entry])
  );

  for (const entry of validateKnowledgeEntries(incomingEntries)) {
    const existing = merged.get(entry.id);
    merged.set(entry.id, existing ? { ...existing, ...entry } : entry);
  }

  return [...merged.values()];
}

export function getKnowledgeOverrides(baseEntries, importedEntries) {
  const baseById = new Map(
    validateKnowledgeEntries(baseEntries).map((entry) => [entry.id, entry])
  );

  return validateKnowledgeEntries(importedEntries).filter((entry) => {
    const baseEntry = baseById.get(entry.id);
    return (
      !baseEntry ||
      baseEntry.answer !== entry.answer ||
      JSON.stringify(baseEntry.keywords) !== JSON.stringify(entry.keywords)
    );
  });
}

export function createKnowledgeExport(baseData, customEntries) {
  if (!baseData || !Array.isArray(baseData.qaData)) {
    throw new Error('Dữ liệu gốc không có cấu trúc trafficSafetyData.json.');
  }

  return {
    ...baseData,
    qaData: mergeKnowledgeEntries(baseData.qaData, customEntries),
  };
}

/**
 * Tải lịch sử tin nhắn đã lưu từ localStorage (chuẩn hóa trạng thái isStreaming về false).
 */
export function loadChatHistory(customStorage) {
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
      .filter(
        (item) =>
          item &&
          typeof item.id === 'string' &&
          (item.sender === 'user' || item.sender === 'bot') &&
          typeof item.text === 'string'
      )
      .map((item) => ({
        id: item.id,
        sender: item.sender,
        text: item.text,
        time: typeof item.time === 'string' ? item.time : '00:00',
        ...(typeof item.unknownQuestion === 'string' ? { unknownQuestion: item.unknownQuestion } : {}),
        ...(item.knowledgeOrigin === 'user_learning' ? { knowledgeOrigin: 'user_learning' } : {}),
        isStreaming: false,
      }));
  } catch {
    return [];
  }
}

/**
 * Lưu danh sách tin nhắn vào localStorage.
 */
export function saveChatHistory(messages, customStorage) {
  const storage = resolveStorage(customStorage);
  if (!storage || !Array.isArray(messages) ||
    !canReplaceStoredValue(storage, CHAT_STORAGE_KEY, (value) =>
      Array.isArray(value) && value.every((item) =>
        item && typeof item.id === 'string' &&
        (item.sender === 'user' || item.sender === 'bot') &&
        typeof item.text === 'string'
      )
    )) return false;

  try {
    const serializable = messages.map((msg) => ({
      id: msg.id,
      sender: msg.sender,
      text: msg.text,
      time: msg.time,
      ...(typeof msg.unknownQuestion === 'string' ? { unknownQuestion: msg.unknownQuestion } : {}),
      ...(msg.knowledgeOrigin === 'user_learning' ? { knowledgeOrigin: 'user_learning' } : {}),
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
export function clearChatHistory(customStorage) {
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
export const LEARNING_HISTORY_KEY = 'custom_learning_history';
export const LEARNING_SETTINGS_KEY = 'custom_learning_settings';
export const BASE_DATA_BACKUP_KEY = 'demi_bundled_knowledge_backup_v1';
export const BACKUP_FORMAT = 'demi-backup';
export const BACKUP_SCHEMA_VERSION = 1;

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

function safeRead(storage, key, fallback) {
  try { const raw = storage?.getItem(key); return raw ? JSON.parse(raw) : fallback; }
  catch { return fallback; }
}
function safeWrite(storage, key, value) {
  try { if (!storage) return false; storage.setItem(key, JSON.stringify(value)); return true; }
  catch { return false; }
}
function canReplaceStoredValue(storage, key, validator) {
  try {
    const raw = storage?.getItem(key);
    if (raw === null || raw === undefined) return true;
    return Boolean(validator(JSON.parse(raw)));
  } catch {
    return false;
  }
}
function validateLearnedEntries(entries) {
  if (!Array.isArray(entries) || entries.length > MAX_LEARNED_ENTRIES) return null;
  const ids = new Set();

  for (const item of entries) {
    const invalidKeywords = item?.keywords !== undefined &&
      (!Array.isArray(item.keywords) ||
        item.keywords.length > KNOWLEDGE_LIMITS.maxKeywordsPerEntry ||
        item.keywords.some((word) => typeof word !== 'string' || !word.trim()));

    if (!item || typeof item !== 'object' ||
      typeof item.id !== 'string' || !item.id.trim() || ids.has(item.id) ||
      typeof item.question !== 'string' || !item.question.trim() || item.question.length > 500 ||
      typeof item.answer !== 'string' || !item.answer.trim() || item.answer.length > 10000 ||
      (item.status !== undefined && item.status !== 'approved') ||
      (item.source !== undefined && typeof item.source !== 'string') ||
      (item.createdAt !== undefined && (typeof item.createdAt !== 'string' || Number.isNaN(Date.parse(item.createdAt)))) ||
      (item.updatedAt !== undefined && (typeof item.updatedAt !== 'string' || Number.isNaN(Date.parse(item.updatedAt)))) ||
      invalidKeywords) return null;

    ids.add(item.id);
  }

  return entries.map((item) => ({
    ...item,
    keywords: Array.isArray(item.keywords)
      ? [...new Set(item.keywords.map((word) => word.trim()))]
      : [],
  }));
}

function validateUnknownQuestions(items) {
  if (!Array.isArray(items) || items.length > MAX_UNKNOWN_QUESTIONS) return null;
  if (items.some((item) => !item || typeof item.question !== 'string' ||
    !item.question.trim() || (item.createdAt !== undefined && typeof item.createdAt !== 'string'))) return null;
  return items;
}
function validateLearningHistory(items) {
  if (!Array.isArray(items) || items.length > MAX_LEARNING_HISTORY) return null;
  if (items.some((item) => !item || typeof item !== 'object' || typeof item.action !== 'string')) return null;
  return items;
}
export function loadLearnedKnowledge(customStorage) {
  return validateLearnedEntries(safeRead(resolveStorage(customStorage), LEARNED_KEY, [])) || [];
}
export function saveLearnedKnowledge(entries, customStorage) {
  const storage = resolveStorage(customStorage), valid = validateLearnedEntries(entries);
  return Boolean(storage && valid &&
    canReplaceStoredValue(storage, LEARNED_KEY, validateLearnedEntries) &&
    safeWrite(storage, LEARNED_KEY, valid));
}
export function recordUnknownQuestion(question, customStorage) {
  const storage = resolveStorage(customStorage);
  if (!storage || typeof question !== 'string' || !question.trim() ||
    !canReplaceStoredValue(storage, UNKNOWN_QUESTIONS_KEY, validateUnknownQuestions)) return false;
  const items = validateUnknownQuestions(safeRead(storage, UNKNOWN_QUESTIONS_KEY, []));
  if (!items) return false;
  const normalized = normalizeVietnamese(question);
  if (items.some((item) => normalizeVietnamese(item.question) === normalized)) return true;
  return safeWrite(storage, UNKNOWN_QUESTIONS_KEY, [
    { question: question.trim(), createdAt: new Date().toISOString() }, ...items,
  ].slice(0, MAX_UNKNOWN_QUESTIONS));
}
export function loadUnknownQuestions(customStorage) {
  return validateUnknownQuestions(safeRead(resolveStorage(customStorage), UNKNOWN_QUESTIONS_KEY, [])) || [];
}
export function loadLearningHistory(customStorage) {
  const value = safeRead(resolveStorage(customStorage), LEARNING_HISTORY_KEY, []);
  return validateLearningHistory(value) || [];
}
export function recordLearningHistory(event, customStorage) {
  const storage = resolveStorage(customStorage);
  if (!storage || !event || typeof event.action !== 'string' ||
    !canReplaceStoredValue(storage, LEARNING_HISTORY_KEY, validateLearningHistory)) return false;
  const history = [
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

export function deleteLearningHistoryEntry(index, customStorage) {
  const storage = resolveStorage(customStorage);
  const history = loadLearningHistory(storage);
  if (!storage || !Number.isInteger(index) || index < 0 || index >= history.length ||
    !canReplaceStoredValue(storage, LEARNING_HISTORY_KEY, validateLearningHistory)) return false;
  history.splice(index, 1);
  return safeWrite(storage, LEARNING_HISTORY_KEY, history);
}

export function clearLearningHistory(customStorage) {
  const storage = resolveStorage(customStorage);
  if (!storage || !canReplaceStoredValue(storage, LEARNING_HISTORY_KEY, validateLearningHistory)) return false;
  return safeWrite(storage, LEARNING_HISTORY_KEY, []);
}
export function deleteLearnedKnowledge(id, customStorage) {
  const items = loadLearnedKnowledge(customStorage);
  return items.some((item) => item.id === id) &&
    saveLearnedKnowledge(items.filter((item) => item.id !== id), customStorage);
}
export function clearLearnedKnowledge(customStorage) {
  const storage = resolveStorage(customStorage);
  if (!storage) return false;
  const keys = [LEARNED_KEY, UNKNOWN_QUESTIONS_KEY];
  let previous;
  try {
    previous = new Map(keys.map((key) => [key, storage.getItem(key)]));
    keys.forEach((key) => storage.removeItem(key));
    return true;
  } catch {
    try { previous?.forEach((value, key) => value === null ? storage.removeItem(key) : storage.setItem(key, value)); }
    catch { /* best-effort rollback */ }
    return false;
  }
}
export function updateLearnedKnowledge(id, patch, customStorage) {
  const items = loadLearnedKnowledge(customStorage), index = items.findIndex((item) => item.id === id);
  if (index < 0 || !patch || typeof patch !== 'object') return false;
  items[index] = { ...items[index], ...patch, id: items[index].id, updatedAt: new Date().toISOString() };
  return saveLearnedKnowledge(items, customStorage);
}
export function loadLearningSettings(customStorage) {
  const value = safeRead(resolveStorage(customStorage), LEARNING_SETTINGS_KEY, {});
  return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
}
export function saveLearningSettings(settings, customStorage) {
  const storage = resolveStorage(customStorage);
  const validExisting = (value) => value && typeof value === 'object' && !Array.isArray(value);
  const validCount = settings?.learningCount === undefined ||
    (Number.isSafeInteger(settings.learningCount) && settings.learningCount >= 0);
  return Boolean(storage && settings && typeof settings === 'object' &&
    !Array.isArray(settings) && validCount &&
    canReplaceStoredValue(storage, LEARNING_SETTINGS_KEY, validExisting) &&
    safeWrite(storage, LEARNING_SETTINGS_KEY, settings));
}
export function createLearningSnapshot(customStorage) {
  const history = loadLearningHistory(customStorage).map(({ before, ...event }) => event);
  return { learned: loadLearnedKnowledge(customStorage), unknown: loadUnknownQuestions(customStorage), history };
}
export function restoreLearningSnapshot(snapshot, customStorage) {
  if (!snapshot || !validateLearnedEntries(snapshot.learned) ||
    !validateUnknownQuestions(snapshot.unknown) || !validateLearningHistory(snapshot.history)) return false;
  const storage = resolveStorage(customStorage);
  if (!storage) return false;
  const values = new Map([
    [LEARNED_KEY, JSON.stringify(snapshot.learned)],
    [UNKNOWN_QUESTIONS_KEY, JSON.stringify(snapshot.unknown)],
    [LEARNING_HISTORY_KEY, JSON.stringify(snapshot.history)],
  ]);
  let previous;
  try {
    previous = new Map([...values.keys()].map((key) => [key, storage.getItem(key)]));
    values.forEach((value, key) => storage.setItem(key, value));
    return true;
  } catch {
    try { previous?.forEach((value, key) => value === null ? storage.removeItem(key) : storage.setItem(key, value)); }
    catch { /* best-effort rollback */ }
    return false;
  }
}

function validateBackupPayload(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload) ||
    payload.format !== BACKUP_FORMAT ||
    payload.schemaVersion !== BACKUP_SCHEMA_VERSION) {
    throw new Error('Định dạng hoặc phiên bản backup Demi không được hỗ trợ.');
  }
  if (!payload.bundledKnowledge || typeof payload.bundledKnowledge !== 'object') {
    throw new Error('Backup thiếu dữ liệu kiến thức gốc.');
  }
  const bundledKnowledge = parseKnowledgeFile(JSON.stringify(payload.bundledKnowledge));
  if (!payload.storage || typeof payload.storage !== 'object' || Array.isArray(payload.storage)) {
    throw new Error('Backup thiếu vùng dữ liệu cá nhân.');
  }

  const storage = {};
  for (const key of BACKUP_STORAGE_KEYS) {
    if (!Object.prototype.hasOwnProperty.call(payload.storage, key)) {
      throw new Error(`Backup thiếu trường lưu trữ: ${key}.`);
    }
    const value = payload.storage[key];
    if (value === null) {
      storage[key] = null;
      continue;
    }
    let valid = false;
    switch (key) {
      case CHAT_STORAGE_KEY:
        valid = Array.isArray(value) && value.every((item) =>
          item && typeof item.id === 'string' &&
          (item.sender === 'user' || item.sender === 'bot') &&
          typeof item.text === 'string'
        );
        break;
      case CUSTOM_KNOWLEDGE_KEY:
        valid = Boolean(validateKnowledgeEntries(value, KNOWLEDGE_LIMITS.maxCustomEntries));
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
      case LEARNING_SETTINGS_KEY:
        valid = Boolean(value && typeof value === 'object' && !Array.isArray(value) &&
          (value.learningCount === undefined ||
            (Number.isSafeInteger(value.learningCount) && value.learningCount >= 0)));
        break;
      default:
        valid = false;
    }
    if (!valid) throw new Error(`Dữ liệu backup không hợp lệ tại trường ${key}.`);
    storage[key] = value;
  }

  return {
    format: BACKUP_FORMAT,
    schemaVersion: BACKUP_SCHEMA_VERSION,
    app: 'Demi',
    exportedAt: typeof payload.exportedAt === 'string' ? payload.exportedAt : '',
    bundledKnowledge,
    storage,
  };
}

export function createFullBackup(bundledKnowledge, customStorage, storageOverrides = {}) {
  const target = resolveStorage(customStorage);
  if (!target) throw new Error('Không thể truy cập bộ nhớ trình duyệt để tạo backup.');
  const overrideKeys = Object.keys(storageOverrides);
  for (const key of overrideKeys) {
    if (!BACKUP_STORAGE_KEYS.includes(key)) {
      throw new Error(`Trường backup không được hỗ trợ: ${key}.`);
    }
  }

  const storage = {};
  for (const key of BACKUP_STORAGE_KEYS) {
    if (Object.prototype.hasOwnProperty.call(storageOverrides, key)) {
      storage[key] = storageOverrides[key];
      continue;
    }
    const raw = target.getItem(key);
    storage[key] = raw === null ? null : JSON.parse(raw);
  }

  return validateBackupPayload({
    format: BACKUP_FORMAT,
    schemaVersion: BACKUP_SCHEMA_VERSION,
    app: 'Demi',
    exportedAt: new Date().toISOString(),
    bundledKnowledge,
    storage,
  });
}

export function parseFullBackup(jsonText) {
  let parsed;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    throw new Error('Tệp backup không phải JSON hợp lệ.');
  }
  return validateBackupPayload(parsed);
}

export function restoreFullBackup(payload, customStorage) {
  let backup;
  try {
    backup = validateBackupPayload(payload);
  } catch {
    return false;
  }
  const target = resolveStorage(customStorage);
  if (!target) return false;

  const writes = new Map(BACKUP_STORAGE_KEYS.map((key) => [
    key,
    backup.storage[key] === null ? null : JSON.stringify(backup.storage[key]),
  ]));
  writes.set(BASE_DATA_BACKUP_KEY, JSON.stringify(backup.bundledKnowledge));
  let previous;
  try {
    previous = new Map([...writes.keys()].map((key) => [key, target.getItem(key)]));
    writes.forEach((value, key) => {
      if (value === null) target.removeItem(key);
      else target.setItem(key, value);
    });
    return true;
  } catch {
    try {
      previous?.forEach((value, key) => {
        if (value === null) target.removeItem(key);
        else target.setItem(key, value);
      });
    } catch {
      // Best-effort rollback if the browser storage remains unavailable.
    }
    return false;
  }
}

export function loadBundledKnowledgeBackup(fallback, customStorage) {
  const target = resolveStorage(customStorage);
  if (!target) return fallback;
  try {
    const raw = target.getItem(BASE_DATA_BACKUP_KEY);
    if (!raw) return fallback;
    return parseKnowledgeFile(raw);
  } catch {
    return fallback;
  }
}

function questionText(item) {
  return [item?.question || '', ...(Array.isArray(item?.keywords) ? item.keywords : [])].join(' ');
}
export function semanticDuplicate(left, right) {
  const a = questionText(left), b = questionText(right);
  if (!normalizeVietnamese(a) || !normalizeVietnamese(b) || !areQuestionsCompatible(a, b)) return false;
  const leftDimensions = getQuestionDimensions(a);
  const rightDimensions = getQuestionDimensions(b);
  const sharesAction = leftDimensions.actions.some((value) => rightDimensions.actions.includes(value));
  const similarity = calculateSimilarity(a, b);
  return similarity >= 0.48 || (sharesAction && similarity >= 0.4);
}
function findSemanticMatch(candidate, entries) {
  for (let index = 0; index < entries.length; index += 1) {
    const existing = entries[index];
    const existingPhrases = [existing.question, ...(Array.isArray(existing.keywords) ? existing.keywords : [])].filter(Boolean);
    if (existingPhrases.some((phrase) => semanticDuplicate(
      { question: candidate.question }, { question: phrase },
    ))) return { index, existing };
  }
  return null;
}
function validateExportCandidate(entry) {
  return Boolean(entry && typeof entry.question === 'string' && entry.question.trim() && entry.question.length <= 500 &&
    typeof entry.answer === 'string' && entry.answer.trim() &&
    entry.answer.length <= KNOWLEDGE_LIMITS.maxAnswerLength &&
    (entry.keywords === undefined || (Array.isArray(entry.keywords) &&
      entry.keywords.length <= KNOWLEDGE_LIMITS.maxKeywordsPerEntry &&
      entry.keywords.every((word) => typeof word === 'string' && word.trim()))));
}
export function createKnowledgeExportReport(baseData, learnedEntries) {
  if (!baseData || typeof baseData !== 'object' || Array.isArray(baseData) ||
    !Array.isArray(baseData.qaData) || !Array.isArray(learnedEntries)) {
    throw new Error('Dữ liệu gốc hoặc danh sách kiến thức học không hợp lệ.');
  }
  const qaData = [...baseData.qaData], added = [], duplicates = [], conflicts = [];
  const ids = new Set(qaData.map((item) => item?.id).filter(Boolean));
  learnedEntries.forEach((entry, learnedIndex) => {
    if (!validateExportCandidate(entry)) {
      conflicts.push({ learnedIndex, entry, reason: 'Câu hỏi, câu trả lời hoặc keywords không hợp lệ.' });
      return;
    }
    const candidate = { question: entry.question.trim(), answer: entry.answer.trim() };
    const match = findSemanticMatch(candidate, [...qaData, ...added]);
    if (match) {
      const conflict = {
        learnedIndex, entry, existingIndex: match.index,
        existing: { ...match.existing, question: match.existing.question || (match.existing.keywords || []).join(', ') },
        reason: match.existing.answer === candidate.answer
          ? 'Bản ghi trùng ngữ nghĩa và cùng câu trả lời.'
          : 'Câu hỏi gần nghĩa nhưng câu trả lời khác; cần chọn bản ghi giữ lại.',
        sameAnswer: match.existing.answer === candidate.answer,
      };
      if (conflict.sameAnswer) duplicates.push(conflict);
      else conflicts.push(conflict);
      return;
    }
    const id = typeof entry.id === 'string' ? entry.id.trim() : '';
    if (!id || ids.has(id)) {
      conflicts.push({ learnedIndex, entry, reason: 'ID bị trống hoặc trùng với bản ghi khác.' });
      return;
    }
    ids.add(id);
    const record = {
      id,
      keywords: [...new Set([entry.question.trim(), ...(entry.keywords || [])])],
      answer: entry.answer.trim(),
    };
    added.push(record);
    qaData.push(record);
  });
  return {
    data: { ...baseData, qaData }, conflicts, duplicates,
    stats: {
      original: baseData.qaData.length, learned: learnedEntries.length,
      added: added.length, duplicates: duplicates.length,
      conflicts: conflicts.length, skipped: 0, total: qaData.length,
    },
  };
}
export function resolveKnowledgeExportConflicts(baseData, learnedEntries, resolutions) {
  const report = createKnowledgeExportReport(baseData, learnedEntries);
  if (!report.conflicts.length) return report;

  if (!Array.isArray(resolutions) || resolutions.length !== report.conflicts.length ||
    resolutions.some((choice) => !['keep_existing', 'keep_learned', 'skip'].includes(choice))) {
    return report;
  }

  const choiceByLearnedIndex = new Map(
    report.conflicts.map((conflict, index) => [conflict.learnedIndex, resolutions[index]]),
  );
  if (report.conflicts.some((conflict, index) =>
    resolutions[index] === 'keep_learned' && !validateExportCandidate(conflict.entry))) return report;
  const qaData = [...baseData.qaData];
  const ids = new Set(qaData.map((item) => item?.id).filter(Boolean));
  let added = 0;
  let skipped = 0;

  learnedEntries.forEach((entry, learnedIndex) => {
    if (!validateExportCandidate(entry)) {
      const choice = choiceByLearnedIndex.get(learnedIndex);
      if (choice === 'keep_learned') return;
      skipped += 1;
      return;
    }

    const candidate = {
      question: entry.question.trim(),
      answer: entry.answer.trim(),
    };
    const match = findSemanticMatch(candidate, qaData);
    const choice = choiceByLearnedIndex.get(learnedIndex);

    if (match) {
      if (match.existing.answer === candidate.answer) return;
      if (choice !== 'keep_learned') {
        skipped += 1;
        return;
      }

      const existing = qaData[match.index];
      const existingScope = [
        existing.question || '',
        ...(Array.isArray(existing.keywords) ? existing.keywords : []),
      ].join(' ');

      if (areQuestionScopesEquivalent(candidate.question, existingScope)) {
        // Only replace in-place when the legal scope is exactly equivalent.
        // Preserve all original fields and the source QA record schema.
        qaData[match.index] = {
          ...existing,
          keywords: [...new Set([
            ...(Array.isArray(existing.keywords) ? existing.keywords : []),
            entry.question.trim(),
            ...(entry.keywords || []),
          ])],
          answer: candidate.answer,
        };
        return;
      }

      // A narrower/broader scope is related, not interchangeable. Keep the
      // original answer intact and add the explicitly selected learned item.
      let generatedId = typeof entry.id === 'string' ? entry.id.trim() : '';
      if (!generatedId || ids.has(generatedId)) {
        let suffix = 1;
        generatedId = `learned-${learnedIndex}-${suffix}`;
        while (ids.has(generatedId)) generatedId = `learned-${learnedIndex}-${++suffix}`;
      }
      ids.add(generatedId);
      qaData.push({
        id: generatedId,
        keywords: [...new Set([entry.question.trim(), ...(entry.keywords || [])])],
        answer: candidate.answer,
      });
      added += 1;
      return;
    }

    const requestedId = typeof entry.id === 'string' ? entry.id.trim() : '';
    if (!requestedId || ids.has(requestedId)) {
      if (choice !== 'keep_learned') {
        skipped += 1;
        return;
      }
      let suffix = 1;
      let generatedId = `learned-${learnedIndex}-${suffix}`;
      while (ids.has(generatedId)) generatedId = `learned-${learnedIndex}-${++suffix}`;
      ids.add(generatedId);
      qaData.push({
        id: generatedId,
        keywords: [...new Set([entry.question.trim(), ...(entry.keywords || [])])],
        answer: candidate.answer,
      });
      added += 1;
      return;
    }

    ids.add(requestedId);
    qaData.push({
      id: requestedId,
      keywords: [...new Set([entry.question.trim(), ...(entry.keywords || [])])],
      answer: candidate.answer,
    });
    added += 1;
  });

  const data = { ...baseData, qaData };
  return {
    data,
    conflicts: [],
    duplicates: report.duplicates,
    stats: {
      ...report.stats,
      added,
      conflicts: 0,
      total: qaData.length,
      skipped,
    },
  };
}
