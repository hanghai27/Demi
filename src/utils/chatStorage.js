export const CHAT_STORAGE_KEY = 'demi_atgt_chat_history_v1';
export const CUSTOM_KNOWLEDGE_KEY = 'demi_atgt_custom_knowledge_v1';
export const CUSTOM_KNOWLEDGE_BASE_KEY = 'demi_atgt_custom_knowledge_base_v1';

export const KNOWLEDGE_LIMITS = Object.freeze({
  maxFileEntries: 1000,
  maxCustomEntries: 500,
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
    return {
      id,
      keywords: [...new Set(entry.keywords.map((keyword) => keyword.trim()))],
      answer: entry.answer.trim(),
    };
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
  if (!storage) {
    return [];
  }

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
      const baseIds = new Set(
        validateKnowledgeEntries(baseEntries).map((entry) => entry.id)
      );
      const retainedEntries = entries.filter(
        (entry) => !baseIds.has(entry.id)
      );
      storage.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify(retainedEntries));
      storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, baseSignature);
      return retainedEntries;
    }

    return entries;
  } catch (error) {
    console.error('Không thể tải dữ liệu học cục bộ:', error);
    return [];
  }
}

export function saveCustomKnowledge(entries, customStorage, baseSignature) {
  const storage = resolveStorage(customStorage);
  if (!storage) {
    return false;
  }

  try {
    const validated = validateKnowledgeEntries(
      entries,
      KNOWLEDGE_LIMITS.maxCustomEntries
    );
    if (baseSignature !== undefined) {
      if (storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY) !== baseSignature) {
        storage.removeItem(CUSTOM_KNOWLEDGE_KEY);
        storage.setItem(CUSTOM_KNOWLEDGE_BASE_KEY, baseSignature);
      }
    }
    storage.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify(validated));
    return true;
  } catch (error) {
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
    Object.keys(parsed).length !== requiredKeys.length ||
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
    merged.set(entry.id, entry);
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
  if (!storage || !Array.isArray(messages)) {
    return false;
  }

  try {
    const serializable = messages.map((msg) => ({
      id: msg.id,
      sender: msg.sender,
      text: msg.text,
      time: msg.time,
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

export const LEARNED_KEY='custom_learned', UNKNOWN_QUESTIONS_KEY='custom_unknown_questions', LEARNING_HISTORY_KEY='custom_learning_history', LEARNING_SETTINGS_KEY='custom_learning_settings';
function safeRead(storage,key,fallback){try{const raw=storage?.getItem(key);return raw?JSON.parse(raw):fallback;}catch{return fallback;}}
function safeWrite(storage,key,value){try{storage.setItem(key,JSON.stringify(value));return true;}catch{return false;}}
export function loadLearnedKnowledge(customStorage){const s=resolveStorage(customStorage),v=safeRead(s,LEARNED_KEY,[]);return Array.isArray(v)?v.filter(x=>x&&typeof x.id==='string'&&typeof x.question==='string'&&typeof x.answer==='string'):[];}
export function saveLearnedKnowledge(entries,customStorage){const s=resolveStorage(customStorage);return !!s&&Array.isArray(entries)&&safeWrite(s,LEARNED_KEY,entries);}
export function recordUnknownQuestion(question,customStorage){const s=resolveStorage(customStorage);if(!s||typeof question!=='string'||!question.trim())return false;const v=safeRead(s,UNKNOWN_QUESTIONS_KEY,[]);if(!Array.isArray(v))return false;const q=question.trim().toLocaleLowerCase('vi');if(v.some(x=>String(x.question||'').trim().toLocaleLowerCase('vi')===q))return true;return safeWrite(s,UNKNOWN_QUESTIONS_KEY,[{question:question.trim(),createdAt:new Date().toISOString()},...v].slice(0,1000));}
export function loadUnknownQuestions(customStorage){const v=safeRead(resolveStorage(customStorage),UNKNOWN_QUESTIONS_KEY,[]);return Array.isArray(v)?v:[];}
export function loadLearningHistory(customStorage){const v=safeRead(resolveStorage(customStorage),LEARNING_HISTORY_KEY,[]);return Array.isArray(v)?v:[];}
export function recordLearningHistory(event,customStorage){const s=resolveStorage(customStorage);if(!s)return false;return safeWrite(s,LEARNING_HISTORY_KEY,[{...event,at:new Date().toISOString()},...loadLearningHistory(s)].slice(0,2000));}
export function deleteLearnedKnowledge(id,customStorage){return saveLearnedKnowledge(loadLearnedKnowledge(customStorage).filter(x=>x.id!==id),customStorage);}
export function clearLearnedKnowledge(customStorage){const s=resolveStorage(customStorage);if(!s)return false;try{for(const k of [LEARNED_KEY,UNKNOWN_QUESTIONS_KEY,LEARNING_HISTORY_KEY])s.removeItem(k);return true;}catch{return false;}}
export function updateLearnedKnowledge(id,patch,customStorage){const a=loadLearnedKnowledge(customStorage),i=a.findIndex(x=>x.id===id);if(i<0)return false;a[i]={...a[i],...patch,updatedAt:new Date().toISOString()};return saveLearnedKnowledge(a,customStorage);}
export function createKnowledgeExportReport(baseData,learnedEntries){
 if(!baseData||!Array.isArray(baseData.qaData))throw new Error('Dữ liệu gốc không hợp lệ.');
 const base=baseData.qaData,added=[],conflicts=[],duplicates=[];
 const norm=s=>String(s||'').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/[^a-z0-9\s]/g,' ').replace(/\s+/g,' ').trim();
 for(const e of Array.isArray(learnedEntries)?learnedEntries:[]){
  if(!e||!e.question?.trim()||!e.answer?.trim()){conflicts.push({entry:e,reason:'Câu hỏi hoặc câu trả lời rỗng'});continue;}
  const q=norm(e.question),same=base.find(x=>(x.keywords||[]).some(k=>norm(k)===q))||added.find(x=>(x.keywords||[]).some(k=>norm(k)===q));
  if(same){if(same.answer!==e.answer)conflicts.push({entry:e,existing:same,reason:'Trùng câu hỏi nhưng câu trả lời khác'});else duplicates.push(e);continue;}
  added.push({id:e.id,keywords:[...new Set([e.question,...(e.keywords||[])])],answer:e.answer});
 }
 const data={...baseData,qaData:[...base,...added]};
 return {data,conflicts,stats:{original:base.length,learned:(learnedEntries||[]).length,added:added.length,duplicates:duplicates.length,conflicts:conflicts.length,total:data.qaData.length}};
}
