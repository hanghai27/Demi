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
export function recordUnknownQuestion(question,customStorage){
 const store=resolveStorage(customStorage);if(!store||typeof question!=='string'||!question.trim())return false;
 const items=safeRead(store,UNKNOWN_QUESTIONS_KEY,[]);if(!Array.isArray(items))return false;
 const norm=value=>String(value||'').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/[^a-z0-9\s]/g,' ').replace(/\s+/g,' ').trim();
 const key=norm(question);if(items.some(item=>norm(item.question)===key))return true;
 return safeWrite(store,UNKNOWN_QUESTIONS_KEY,[{question:question.trim(),createdAt:new Date().toISOString()},...items].slice(0,1000));
}
export function loadUnknownQuestions(customStorage){const value=safeRead(resolveStorage(customStorage),UNKNOWN_QUESTIONS_KEY,[]);return Array.isArray(value)?value:[];}
export function loadLearningHistory(customStorage){const value=safeRead(resolveStorage(customStorage),LEARNING_HISTORY_KEY,[]);return Array.isArray(value)?value:[];}
export function recordLearningHistory(event,customStorage){const store=resolveStorage(customStorage);if(!store)return false;return safeWrite(store,LEARNING_HISTORY_KEY,[{...event,at:new Date().toISOString()},...loadLearningHistory(store)].slice(0,2000));}
export function deleteLearnedKnowledge(id,customStorage){return saveLearnedKnowledge(loadLearnedKnowledge(customStorage).filter(item=>item.id!==id),customStorage);}
export function clearLearnedKnowledge(customStorage){const store=resolveStorage(customStorage);if(!store)return false;try{for(const key of [LEARNED_KEY,UNKNOWN_QUESTIONS_KEY,LEARNING_HISTORY_KEY])store.removeItem(key);return true;}catch{return false;}}
export function updateLearnedKnowledge(id,patch,customStorage){const items=loadLearnedKnowledge(customStorage),index=items.findIndex(item=>item.id===id);if(index<0)return false;items[index]={...items[index],...patch,updatedAt:new Date().toISOString()};return saveLearnedKnowledge(items,customStorage);}
export function loadLearningSettings(customStorage){const value=safeRead(resolveStorage(customStorage),LEARNING_SETTINGS_KEY,{});return value&&typeof value==='object'&&!Array.isArray(value)?value:{};}
export function saveLearningSettings(settings,customStorage){const store=resolveStorage(customStorage);return !!store&&safeWrite(store,LEARNING_SETTINGS_KEY,settings);}
export function createLearningSnapshot(customStorage){const history=loadLearningHistory(customStorage).map(({before,...event})=>event);return {learned:loadLearnedKnowledge(customStorage),unknown:loadUnknownQuestions(customStorage),history};}
export function restoreLearningSnapshot(snapshot,customStorage){if(!snapshot||!Array.isArray(snapshot.learned)||!Array.isArray(snapshot.unknown)||!Array.isArray(snapshot.history))return false;const store=resolveStorage(customStorage);if(!store)return false;try{store.setItem(LEARNED_KEY,JSON.stringify(snapshot.learned));store.setItem(UNKNOWN_QUESTIONS_KEY,JSON.stringify(snapshot.unknown));store.setItem(LEARNING_HISTORY_KEY,JSON.stringify(snapshot.history));return true;}catch{return false;}}
export function semanticDuplicate(left,right){
 const norm=value=>String(value||'').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/[^a-z0-9\s]/g,' ').replace(/\s+/g,' ').trim();
 const a=norm(left.question||''),b=norm(right.question||'');if(!a||!b)return false;
 const vehicles=['xe may','mo to','xe gan may','o to','oto','xe tai','xe khach','xe dap dien'];
 const va=vehicles.filter(value=>a.includes(value)),vb=vehicles.filter(value=>b.includes(value));
 if(va.length&&vb.length&&!va.some(value=>vb.includes(value)))return false;
 const actions=['vuot den do','nong do con','khong doi mu','doi mu','su dung dien thoai','di nguoc chieu','chay qua toc do','cho qua so nguoi'];
 const aa=actions.filter(value=>a.includes(value)),ba=actions.filter(value=>b.includes(value));
 if(aa.length&&ba.length&&!aa.some(value=>ba.includes(value)))return false;
 const conditions=['gay tai nan','khong gay tai nan','co tai nan','khong co tai nan','duoi 18 tuoi','duoi 16 tuoi','duoi 50cc','tren 50cc'];
 const ca=conditions.filter(value=>a.includes(value)),cb=conditions.filter(value=>b.includes(value));
 if(ca.length&&cb.length&&(ca.length!==cb.length||!ca.every(value=>cb.includes(value))))return false;
 const yearsA=a.match(/\b20\d{2}\b/g)||[],yearsB=b.match(/\b20\d{2}\b/g)||[];
 if(yearsA.length&&yearsB.length&&!yearsA.some(value=>yearsB.includes(value)))return false;
 const negatives=['khong','chua','duoc','khong duoc','chua duoc'];
 const na=negatives.filter(value=>new RegExp('(^| )'+value+'( |$)').test(a)),nb=negatives.filter(value=>new RegExp('(^| )'+value+'( |$)').test(b));
 if(na.join('|')!==nb.join('|')&&(na.length||nb.length))return false;
 const ta=new Set(a.split(' ').filter(value=>value.length>2)),tb=new Set(b.split(' ').filter(value=>value.length>2));
 const overlap=[...ta].filter(value=>tb.has(value)).length/Math.max(1,new Set([...ta,...tb]).size);
 const at=a.split(' ').filter(value=>value.length>2),bt=b.split(' ').filter(value=>value.length>2);
 return a===b||(Math.min(at.length,bt.length)>=3&&(a.includes(b)||b.includes(a)))||overlap>=0.5;
}
export function createKnowledgeExportReport(baseData,learnedEntries){
 if(!baseData||!Array.isArray(baseData.qaData))throw new Error('Dữ liệu gốc không hợp lệ.');
 const base=baseData.qaData,added=[],conflicts=[],duplicates=[];
 for(const entry of Array.isArray(learnedEntries)?learnedEntries:[]){
  if(!entry||typeof entry.question!=='string'||!entry.question.trim()||typeof entry.answer!=='string'||!entry.answer.trim()){conflicts.push({entry,reason:'Câu hỏi hoặc câu trả lời rỗng'});continue;}
  const candidate={id:entry.id,question:entry.question,keywords:[...new Set([entry.question,...(entry.keywords||[])])],answer:entry.answer};
  const same=[...base,...added].find(item=>(item.keywords||[]).some(keyword=>semanticDuplicate(candidate,{question:keyword,answer:item.answer})));
  if(same){if(same.answer===candidate.answer)duplicates.push(entry);else conflicts.push({entry,existing:same,reason:'Câu hỏi có ngữ nghĩa gần giống nhưng câu trả lời khác'});continue;}
  added.push({id:candidate.id,keywords:candidate.keywords,answer:candidate.answer});
 }
 const data={...baseData,qaData:[...base,...added]};
 return {data,conflicts,stats:{original:base.length,learned:(learnedEntries||[]).length,added:added.length,duplicates:duplicates.length,conflicts:conflicts.length,total:data.qaData.length}};
}
export function resolveKnowledgeExportConflicts(baseData,learnedEntries,resolutions){
 const report=createKnowledgeExportReport(baseData,learnedEntries);if(!report.conflicts.length)return report;
 const choices=Array.isArray(resolutions)?resolutions:[],accepted=[...report.data.qaData];
 report.conflicts.forEach((conflict,index)=>{
  const choice=choices[index];if(!choice||choice==='skip'||choice==='keep_existing')return;
  if(choice==='keep_learned'&&conflict.entry?.question&&conflict.entry?.answer){
   const match=accepted.findIndex(item=>(item.keywords||[]).some(keyword=>semanticDuplicate(conflict.entry,{question:keyword,answer:item.answer})));
   const record={id:accepted[match]?.id||conflict.entry.id,keywords:[...new Set([conflict.entry.question,...(conflict.entry.keywords||[])])],answer:conflict.entry.answer};
   if(match>=0)accepted[match]=record;else accepted.push(record);
  }
 });
 const data={...baseData,qaData:accepted};
 return {data,conflicts:[],stats:{...report.stats,added:accepted.length-baseData.qaData.length,conflicts:0,total:accepted.length}};
}
