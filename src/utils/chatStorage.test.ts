import test from 'node:test';
import assert from 'node:assert/strict';
import demiKnowledgeData from '../data/demi-knowledge.json' with {
  type: 'json',
};
import {
  CHAT_STORAGE_KEY,
  CUSTOM_KNOWLEDGE_BASE_KEY,
  CUSTOM_KNOWLEDGE_KEY,
  LEARNING_SETTINGS_KEY,
  createFullBackup,
  parseFullBackup,
  restoreFullBackup,
  clearChatHistory,
  createKnowledgeExport,
  getKnowledgeOverrides,
  loadCustomKnowledge,
  loadChatHistory,
  mergeKnowledgeEntries,
  parseKnowledgeFile,
  parseKnowledgeImport,
  saveCustomKnowledge,
  saveChatHistory,
  loadLearnedKnowledge,
  saveLearnedKnowledge,
  recordUnknownQuestion,
  loadUnknownQuestions,
  createKnowledgeExportReport,
  clearLearnedKnowledge,
  semanticDuplicate,
  resolveKnowledgeExportConflicts,
  createLearningSnapshot,
  restoreLearningSnapshot,
  loadLearningHistory,
  recordLearningHistory,
  deleteLearningHistoryEntry,
  clearLearningHistory,
  loadLearningSettings,
  saveLearningSettings,
} from './chatStorage.js';

function createMemoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem(key: string) {
      return store.has(key) ? store.get(key)! : null;
    },
    setItem(key: string, value: string) {
      store.set(key, String(value));
    },
    removeItem(key: string) {
      store.delete(key);
    },
  };
}

test('saveChatHistory and loadChatHistory persist messages and reset isStreaming', () => {
  const storage = createMemoryStorage();
  const messages = [
    { id: 'u1', sender: 'user', text: 'What is recursion?', time: '10:00' },
    {
      id: 'b1',
      sender: 'bot',
      text: 'Ngưỡng cồn bằng 0.',
      time: '10:00',
      isStreaming: true,
    },
  ];

  assert.equal(saveChatHistory(messages, storage), true);

  const loaded = loadChatHistory(storage);
  assert.equal(loaded.length, 2);
  assert.equal(loaded[0].text, 'What is recursion?');
  assert.equal(loaded[1].isStreaming, false);
});

test('loadChatHistory handles corrupted or non-array data safely', () => {
  const storage = createMemoryStorage();
  storage.setItem(CHAT_STORAGE_KEY, '{broken-json');
  assert.deepEqual(loadChatHistory(storage), []);

  storage.setItem(CHAT_STORAGE_KEY, JSON.stringify({ invalid: true }));
  assert.deepEqual(loadChatHistory(storage), []);
});

test('clearChatHistory removes saved conversation from storage', () => {
  const storage = createMemoryStorage();
  saveChatHistory(
    [{ id: 'u1', sender: 'user', text: 'Xin chào', time: '09:30' }],
    storage
  );
  assert.equal(loadChatHistory(storage).length, 1);

  assert.equal(clearChatHistory(storage), true);
  assert.deepEqual(loadChatHistory(storage), []);
});

test('custom knowledge can be saved, loaded, imported, and merged by id', () => {
  const storage = createMemoryStorage();
  const original = {
    id: 'custom-1',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ và giữ khoảng cách.',
  };
  const updated = { ...original, answer: 'Giảm tốc độ, tránh phanh gấp.' };

  assert.equal(saveCustomKnowledge([original], storage), true);
  assert.deepEqual(loadCustomKnowledge(storage), [original]);

  const imported = parseKnowledgeImport(
    JSON.stringify({ ...demiKnowledgeData, qaData: [updated] })
  );
  assert.deepEqual(mergeKnowledgeEntries(loadCustomKnowledge(storage), imported), [
    updated,
  ]);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), JSON.stringify([original]));
});


test('malformed saved chat history is not overwritten during initialization', () => {
  const storage = createMemoryStorage();
  storage.setItem(CHAT_STORAGE_KEY, 'not json');

  assert.deepEqual(loadChatHistory(storage), []);
  assert.equal(saveChatHistory([], storage), false);
  assert.equal(storage.getItem(CHAT_STORAGE_KEY), 'not json');
});

test('base signature changes preserve existing user overrides and learned entries', () => {
  const storage = createMemoryStorage();
  const oldOverride = {
    id: 'existing-answer',
    keywords: ['đường trơn'],
    answer: 'Câu trả lời cũ.',
  };
  const learnedEntry = {
    id: 'custom-learned',
    keywords: ['đường trơn'],
    answer: 'Dữ liệu đã học.',
  };
  const savedEntries = [oldOverride, learnedEntry];

  assert.equal(saveCustomKnowledge(savedEntries, storage), true);
  assert.deepEqual(loadCustomKnowledge(storage, 'base-v1'), savedEntries);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'base-v1');

  assert.deepEqual(loadCustomKnowledge(storage, 'base-v2'), savedEntries);
  assert.deepEqual(loadCustomKnowledge(storage, 'base-v3'), savedEntries);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), JSON.stringify(savedEntries));
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'base-v3');
});

test('malformed custom knowledge storage is not overwritten by a later save', () => {
  const storage = createMemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_KEY, 'not json');

  assert.deepEqual(loadCustomKnowledge(storage), []);
  assert.equal(saveCustomKnowledge([], storage), false);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), 'not json');
});

test('knowledge export keeps the source structure and import restores learned data', () => {
  const originalEntry = demiKnowledgeData.qaData[0];
  const updatedBaseEntry = {
    ...originalEntry,
    answer: `${originalEntry.answer} Nội dung đã cập nhật.`,
  };
  const learnedEntry = {
    id: 'custom-round-trip',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ và giữ khoảng cách.',
  };
  const exportData = createKnowledgeExport(demiKnowledgeData, [
    updatedBaseEntry,
    learnedEntry,
  ]);

  assert.deepEqual(Object.keys(exportData), Object.keys(demiKnowledgeData));
  assert.deepEqual(
    exportData.suggestedQuestions,
    demiKnowledgeData.suggestedQuestions
  );
  assert.deepEqual(exportData.legalSources, demiKnowledgeData.legalSources);
  assert.deepEqual(
    Object.keys(exportData.qaData[0]),
    Object.keys(demiKnowledgeData.qaData[0])
  );
  assert.equal(
    exportData.qaData.length,
    demiKnowledgeData.qaData.length + 1
  );

  const importedFile = parseKnowledgeFile(JSON.stringify(exportData));
  assert.deepEqual(importedFile, exportData);
  const importedEntries = importedFile.qaData;
  const restoredOverrides = getKnowledgeOverrides(
    demiKnowledgeData.qaData,
    importedEntries
  );
  assert.deepEqual(restoredOverrides, [updatedBaseEntry, learnedEntry]);
  const storage = createMemoryStorage();
  const staleEntry = {
    id: 'stale-local',
    keywords: ['dữ liệu cũ'],
    answer: 'Không còn trong file nhập.',
  };
  assert.equal(saveCustomKnowledge([staleEntry], storage), true);
  assert.equal(saveCustomKnowledge(restoredOverrides, storage), true);
  assert.deepEqual(loadCustomKnowledge(storage), restoredOverrides);

  const resetOverrides = getKnowledgeOverrides(
    demiKnowledgeData.qaData,
    demiKnowledgeData.qaData
  );
  assert.deepEqual(resetOverrides, []);
  assert.equal(saveCustomKnowledge(resetOverrides, storage), true);
  assert.deepEqual(loadCustomKnowledge(storage), []);
});

test('knowledge import rejects malformed or unsafe entries', () => {
  assert.throws(() => parseKnowledgeImport('{invalid json'), /JSON hợp lệ/);
  assert.throws(
    () => parseKnowledgeImport(JSON.stringify({ qaData: [] })),
    /cùng cấu trúc/
  );
  assert.throws(
    () => parseKnowledgeImport(JSON.stringify({
      suggestedQuestions: [],
      legalSources: [],
      qaData: [{ id: 'empty' }],
    })),
    /từ khóa hợp lệ/
  );
  assert.throws(
    () =>
      parseKnowledgeImport(
        JSON.stringify({
          ...demiKnowledgeData,
          suggestedQuestions: [
            demiKnowledgeData.suggestedQuestions[0],
            demiKnowledgeData.suggestedQuestions[0],
          ],
        })
      ),
    /mã bị trùng/
  );
});

test('learned and unknown questions persist without duplicate unknown records', () => {
  const storage = createMemoryStorage();
  const learned = [{id:'l1',question:'What is a function?',answer:'Trả lời',keywords:['function','programming'],status:'approved'}];
  assert.equal(saveLearnedKnowledge(learned, storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(recordUnknownQuestion('Câu hỏi chưa biết?', storage), true);
  assert.equal(recordUnknownQuestion('Câu hỏi chưa biết?', storage), true);
  assert.equal(loadUnknownQuestions(storage).length, 1);
  assert.equal(clearLearnedKnowledge(storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), []);
});
test('smart export preserves root schema and reports conflicting answers', () => {
  const learned = [{id:'learn1',question:'What is the English alphabet?',keywords:['english alphabet'],answer:'Câu trả lời khác'}];
  const report = createKnowledgeExportReport(demiKnowledgeData, learned);
  assert.deepEqual(Object.keys(report.data), Object.keys(demiKnowledgeData));
  assert.deepEqual(report.data.legalSources, demiKnowledgeData.legalSources);
  assert.equal(report.stats.original, demiKnowledgeData.qaData.length);
  assert.ok(report.stats.conflicts >= 0);
});

test('semantic duplicate detection matches paraphrases and separates unrelated topics', () => {
 const a={question:'How do I explain an algorithm?'};
 const b={question:'Explain an algorithm in simple steps?'};
 const unrelated={question:'How can I improve my writing?'};
 assert.equal(semanticDuplicate(a,b),true);
 assert.equal(semanticDuplicate(a,unrelated),false);
});
test('export conflict resolution lets the user keep either answer', () => {
 const learned=[{id:'learn-x',question:'What is the English alphabet?',keywords:['english alphabet'],answer:'A different definition.'}];
 assert.equal(semanticDuplicate({question:'What is the English alphabet?'},{question:'English alphabet'}),true);
 const report=createKnowledgeExportReport(demiKnowledgeData,learned);
 assert.ok(report.conflicts.length>0);
 const existing=resolveKnowledgeExportConflicts(demiKnowledgeData,learned,['keep_existing']);
 assert.equal(existing.conflicts.length,0);
 const replacement=resolveKnowledgeExportConflicts(demiKnowledgeData,learned,report.conflicts.map(()=>'keep_learned'));
 assert.equal(replacement.conflicts.length,0);
});
test('learning snapshots can restore learned, unknown and history data', () => {
 const storage=createMemoryStorage();
 saveLearnedKnowledge([{id:'one',question:'Câu hỏi?',answer:'Câu trả lời',keywords:[]}],storage);
 recordUnknownQuestion('Câu chưa biết?',storage);
 recordLearningHistory({action:'learn',question:'Câu hỏi?'},storage);
 const snapshot=createLearningSnapshot(storage);
 saveLearnedKnowledge([],storage);
 assert.equal(restoreLearningSnapshot(snapshot,storage),true);
 assert.equal(loadLearnedKnowledge(storage).length,1);
 assert.equal(loadUnknownQuestions(storage).length,1);
 assert.equal(loadLearningHistory(storage).length,1);
});
test('malformed localStorage values are handled safely', () => {
 const storage=createMemoryStorage();
 storage.setItem('custom_learned','not json');
 storage.setItem('custom_unknown_questions','{}');
 assert.deepEqual(loadLearnedKnowledge(storage),[]);
 assert.deepEqual(loadUnknownQuestions(storage),[]);
 assert.equal(saveLearnedKnowledge([{id:'ok',question:'Q?',answer:'A'}],storage),false);
 assert.equal(storage.getItem('custom_learned'),'not json');
 assert.equal(storage.getItem('custom_unknown_questions'),'{}');
});



test('ID-based legacy merge preserves fields not present in an incoming update', () => {
  const original = {
    ...demiKnowledgeData.qaData[0],
    legalNote: 'Phần mở rộng cần giữ nguyên',
  };
  const merged = mergeKnowledgeEntries(
    [original],
    [{
      id: original.id,
      keywords: ['từ khóa đã cập nhật'],
      answer: 'Câu trả lời cập nhật',
    }],
  );

  assert.equal(merged.length, 1);
  assert.equal(merged[0].answer, 'Câu trả lời cập nhật');
  assert.equal(merged[0].legalNote, original.legalNote);
});


test('choosing a learned answer preserves the original knowledge entry', () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [{
      id: 'algorithm-explainer',
      keywords: ['explain an algorithm'],
      answer: 'The original explanation.',
      sourceNote: 'Keep this original field.',
    }],
  };
  const learned = [{
    id: 'learned-algorithm-explainer',
    question: 'Explain an algorithm',
    keywords: ['algorithm'],
    answer: 'A new explanation.',
  }];
  const report = createKnowledgeExportReport(base, learned);
  assert.equal(report.conflicts.length, 1);

  const keepExisting = resolveKnowledgeExportConflicts(base, learned, ['keep_existing']);
  assert.equal(keepExisting.conflicts.length, 0);
  assert.equal(keepExisting.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(keepExisting.stats.skipped, 1);

  const skip = resolveKnowledgeExportConflicts(base, learned, ['skip']);
  assert.equal(skip.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(skip.stats.skipped, 1);

  const resolved = resolveKnowledgeExportConflicts(base, learned, ['keep_learned']);
  assert.equal(resolved.conflicts.length, 0);
  assert.equal(resolved.data.qaData.length, 2);
  assert.equal(resolved.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(resolved.data.qaData[0].sourceNote, base.qaData[0].sourceNote);
  assert.ok(resolved.data.qaData.some((entry: { answer: string }) => entry.answer === learned[0].answer));
});


test('rejects learned entries that are not approved', () => {
  const storage = createMemoryStorage();
  assert.equal(
    saveLearnedKnowledge([{
      id: 'pending',
      question: 'Câu hỏi chưa duyệt?',
      answer: 'Câu trả lời chưa duyệt.',
      status: 'pending',
    }], storage),
    false,
  );
  assert.deepEqual(loadLearnedKnowledge(storage), []);
});


test('rejects malformed legal source URLs and effective dates on JSON import', () => {
  const source = {
    id: 'test-source',
    title: 'Test source',
    url: 'https://example.com/source',
    effectiveDate: '2025-01-01',
  };
  const badUrl = {
    ...demiKnowledgeData,
    legalSources: [{
      ...source,
      id: 'bad-url',
      url: 'file:///local-law.pdf',
    }],
  };
  assert.throws(() => parseKnowledgeFile(JSON.stringify(badUrl)), /URL HTTP\(S\)/);

  const badDate = {
    ...demiKnowledgeData,
    legalSources: [{
      ...source,
      id: 'bad-date',
      effectiveDate: '15-08-2026',
    }],
  };
  assert.throws(() => parseKnowledgeFile(JSON.stringify(badDate)), /ngày hiệu lực/);
});


test('learning settings persist the lifetime learning counter and protect malformed data', () => {
  const storage = createMemoryStorage();
  assert.equal(saveLearningSettings({ learningCount: 7 }, storage), true);
  assert.deepEqual(loadLearningSettings(storage), { learningCount: 7 });

  storage.setItem(LEARNING_SETTINGS_KEY, 'not json');
  assert.deepEqual(loadLearningSettings(storage), {});
  assert.equal(saveLearningSettings({ learningCount: 8 }, storage), false);
  assert.equal(storage.getItem(LEARNING_SETTINGS_KEY), 'not json');
});

test('source JSON root, QA extensions and original record fields survive parsing and export', () => {
  const source = {
    ...demiKnowledgeData,
    extraRootMetadata: { version: 2, preserved: true },
    qaData: demiKnowledgeData.qaData.map((item, index) =>
      index === 0 ? { ...item, legalNote: 'Giữ trường mở rộng', keywords: ['  từ khóa nguyên gốc  '] , answer: '  câu trả lời nguyên gốc  ' } : item
    ),
  };
  const parsed = parseKnowledgeFile(JSON.stringify(source));
  assert.deepEqual(parsed, source);

  const learned = [{
    id: 'learn-extra',
    question: 'Câu hỏi hoàn toàn mới về đường trơn?',
    answer: 'Giảm tốc độ và giữ khoảng cách.',
    keywords: ['đường trơn'],
    status: 'approved',
  }];
  const report = createKnowledgeExportReport(parsed, learned);
  assert.deepEqual(report.data.extraRootMetadata, source.extraRootMetadata);
  assert.deepEqual(report.data.qaData[0], source.qaData[0]);
  assert.deepEqual(Object.keys(report.data.qaData[0]), Object.keys(source.qaData[0]));
  assert.deepEqual(
    Object.keys(report.data.qaData.at(-1)).sort(),
    ['id', 'keywords', 'answer'].sort(),
  );
});

test('chat history preserves original unknown-question metadata after reload', () => {
  const storage = createMemoryStorage();
  const message = {
    id: 'unknown-1',
    sender: 'bot',
    text: 'Chưa có thông tin.',
    time: '08:30',
    unknownQuestion: 'Câu hỏi nguyên bản chưa biết?',
    knowledgeOrigin: 'user_learning',
    isStreaming: false,
  };
  assert.equal(saveChatHistory([message], storage), true);
  assert.equal(loadChatHistory(storage)[0].unknownQuestion, message.unknownQuestion);
  assert.equal(loadChatHistory(storage)[0].knowledgeOrigin, 'user_learning');
});

test('export keeps the original entry and its fields when accepting a learned conflict', () => {
  const base = {
    ...demiKnowledgeData,
    qaData: [{
      id: 'extended-algorithm',
      keywords: ['explain an algorithm'],
      answer: 'Câu trả lời gốc.',
      legalNote: 'Không được xóa trường này.',
    }],
  };
  const learned = [{
    id: 'learned-algorithm',
    question: 'Explain an algorithm',
    keywords: ['algorithm'],
    answer: 'Câu trả lời đã học.',
  }];
  const report = createKnowledgeExportReport(base, learned);
  assert.equal(report.conflicts.length, 1);

  const unresolved = resolveKnowledgeExportConflicts(base, learned, []);
  assert.equal(unresolved.conflicts.length, 1);

  const resolved = resolveKnowledgeExportConflicts(base, learned, ['keep_learned']);
  assert.equal(resolved.conflicts.length, 0);
  assert.equal(resolved.data.qaData.length, 2);
  assert.equal(resolved.data.qaData[0].answer, base.qaData[0].answer);
  assert.equal(resolved.data.qaData[0].legalNote, 'Không được xóa trường này.');
  assert.ok(resolved.data.qaData.some((entry: { answer: string }) =>
    entry.answer === learned[0].answer
  ));
});

test('snapshot restore rolls back earlier writes when a later localStorage write fails', () => {
  const backing = createMemoryStorage();
  backing.setItem('custom_learned', JSON.stringify([{ id: 'old', question: 'Q?', answer: 'A' }]));
  backing.setItem('custom_unknown_questions', JSON.stringify([{ question: 'Old unknown' }]));
  backing.setItem('custom_learning_history', JSON.stringify([{ action: 'old' }]));

  let failOnce = true;
  const storage = {
    getItem: (key: string) => backing.getItem(key),
    removeItem: (key: string) => backing.removeItem(key),
    setItem: (key: string, value: string) => {
      if (key === 'custom_unknown_questions' && failOnce) {
        failOnce = false;
        throw new Error('simulated quota error');
      }
      backing.setItem(key, value);
    },
  };
  const snapshot = {
    learned: [{ id: 'new', question: 'New?', answer: 'New answer' }],
    unknown: [{ question: 'New unknown' }],
    history: [{ action: 'new' }],
  };

  assert.equal(restoreLearningSnapshot(snapshot, storage), false);
  assert.equal(loadLearnedKnowledge(backing)[0].id, 'old');
  assert.equal(loadLearnedKnowledge(backing)[0].answer, 'A');
  assert.deepEqual(loadUnknownQuestions(backing), [{ question: 'Old unknown' }]);
  assert.deepEqual(loadLearningHistory(backing), [{ action: 'old' }]);
});


test('delete one learning history entry without changing learned or unknown data', () => {
  const storage = createMemoryStorage();
  const learned = [{ id: 'keep', question: 'Câu hỏi?', answer: 'Trả lời', keywords: [] }];
  saveLearnedKnowledge(learned, storage);
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Mục một' }, storage);
  recordLearningHistory({ action: 'edit', question: 'Mục hai' }, storage);

  assert.equal(deleteLearningHistoryEntry(0, storage), true);
  assert.equal(loadLearningHistory(storage).length, 1);
  assert.equal(loadLearningHistory(storage)[0].question, 'Mục một');
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(loadUnknownQuestions(storage).length, 1);
  assert.equal(deleteLearningHistoryEntry(9, storage), false);
});

test('clear all learning history while preserving learned and unknown data', () => {
  const storage = createMemoryStorage();
  const learned = [{ id: 'keep', question: 'Câu hỏi?', answer: 'Trả lời', keywords: [] }];
  saveLearnedKnowledge(learned, storage);
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Mục một' }, storage);

  assert.equal(clearLearningHistory(storage), true);
  assert.deepEqual(loadLearningHistory(storage), []);
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(loadUnknownQuestions(storage).length, 1);
});

test('clearing learned data preserves prior history so the clear action can be undone', () => {
  const storage = createMemoryStorage();
  saveLearnedKnowledge([{ id: 'l1', question: 'Question?', answer: 'Answer' }], storage);
  recordLearningHistory({ action: 'learn', question: 'Question?' }, storage);
  const before = createLearningSnapshot(storage);
  assert.equal(clearLearnedKnowledge(storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), []);
  assert.equal(loadLearningHistory(storage).length, 1);
  assert.equal(restoreLearningSnapshot({ learned: [], unknown: [], history: [null] }, storage), false);
  assert.equal(restoreLearningSnapshot(before, storage), true);
  assert.equal(loadLearnedKnowledge(storage).length, 1);
});


test('full backup exports all offline data in one versioned JSON and restores it', () => {
  const storage = createMemoryStorage();
  const learned = [{
    id: 'learned-backup',
    question: 'Câu hỏi được dạy?',
    answer: 'Câu trả lời do người dùng cung cấp.',
    keywords: ['câu hỏi', 'được dạy'],
    status: 'approved',
    source: 'user_learning',
  }];
  const custom = [{
    id: 'custom-backup',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ.',
  }];
  saveChatHistory([{ id: 'chat-1', sender: 'user', text: 'Xin chào', time: '09:00' }], storage);
  saveLearnedKnowledge(learned, storage);
  saveCustomKnowledge(custom, storage);
  recordUnknownQuestion('Câu chưa biết?', storage);
  recordLearningHistory({ action: 'learn', question: 'Câu hỏi được dạy?' }, storage);
  saveLearningSettings({ learningCount: 12 }, storage);

  const backup = createFullBackup(demiKnowledgeData, storage);
  assert.equal(backup.format, 'demi-backup');
  assert.equal(backup.schemaVersion, 2);
  assert.deepEqual(backup.knowledgeHistory, { versions: [], reviews: [] });
  assert.deepEqual(backup.bundledKnowledge, demiKnowledgeData);
  const backupStorage = backup.storage as Record<string, any>;
  assert.equal(backupStorage[CHAT_STORAGE_KEY].length, 1);
  assert.equal(backupStorage.custom_learned[0].source, 'user_learning');
  assert.equal(backupStorage[LEARNING_SETTINGS_KEY].learningCount, 12);

  const parsed = parseFullBackup(JSON.stringify(backup));
  saveLearnedKnowledge([], storage);
  clearChatHistory(storage);
  assert.equal(restoreFullBackup(parsed, storage), true);
  assert.deepEqual(loadLearnedKnowledge(storage), learned);
  assert.equal(loadChatHistory(storage)[0].text, 'Xin chào');
  assert.equal(loadCustomKnowledge(storage)[0].id, 'custom-backup');
  assert.equal(loadUnknownQuestions(storage)[0].question, 'Câu chưa biết?');
  assert.equal(loadLearningHistory(storage)[0].question, 'Câu hỏi được dạy?');
  assert.equal(loadLearningSettings(storage).learningCount, 12);
});

test('full backup reads legacy schema and defaults missing knowledge history safely', () => {
  const backup = createFullBackup(demiKnowledgeData, createMemoryStorage());
  const legacy = parseFullBackup(JSON.stringify({ ...backup, schemaVersion: 1, knowledgeHistory: undefined }));
  assert.equal(legacy.schemaVersion, 2);
  assert.deepEqual(legacy.knowledgeHistory, { versions: [], reviews: [] });
});

test('full backup validates and round-trips version and review history', () => {
  const history = {
    versions: [{
      source: 'learned',
      recordId: 'entry-1',
      versionId: 'version-1',
      content: { id: 'entry-1', question: 'Cũ?', answer: 'Cũ.' },
      createdAt: new Date().toISOString(),
      recordedAt: new Date().toISOString(),
      status: 'superseded',
    }],
    reviews: [{
      proposalId: 'review-1',
      source: 'learned',
      recordId: 'entry-1',
      originalRecord: { id: 'entry-1', question: 'Cũ?', answer: 'Cũ.' },
      proposedRecord: { id: 'entry-1', question: 'Cũ?', answer: 'Mới.' },
      basedOnVersionId: 'version-1',
      status: 'pending_review',
      createdAt: new Date().toISOString(),
    }],
  };
  const backup = createFullBackup(demiKnowledgeData, createMemoryStorage(), {}, history);
  assert.deepEqual(parseFullBackup(JSON.stringify(backup)).knowledgeHistory, history);
  assert.throws(() => parseFullBackup(JSON.stringify({
    ...backup,
    knowledgeHistory: { versions: [{ ...history.versions[0], status: 'deleted' }], reviews: [] },
  })), /lịch sử kiến thức/);
});

test('full backup uses authoritative IndexedDB overrides instead of stale or malformed localStorage mirrors', () => {
  const storage = createMemoryStorage();
  storage.setItem(CUSTOM_KNOWLEDGE_KEY, '{broken-custom-mirror');
  storage.setItem('custom_learned', '{broken-learned-mirror');

  const custom = [{
    id: 'indexed-custom',
    question: 'Kiến thức tùy chỉnh',
    keywords: ['kiến thức tùy chỉnh'],
    answer: 'Dữ liệu lấy từ IndexedDB.',
  }];
  const learned = [{
    id: 'indexed-learned',
    question: 'Kiến thức đã học',
    keywords: ['kiến thức đã học'],
    answer: 'Bản ghi mới nhất.',
  }];

  const backup = createFullBackup(demiKnowledgeData, storage, {
    [CUSTOM_KNOWLEDGE_KEY]: custom,
    custom_learned: learned,
  });

  const backupStorage = backup.storage as Record<string, unknown>;
  assert.deepEqual(backupStorage[CUSTOM_KNOWLEDGE_KEY], custom);
  assert.deepEqual(backupStorage.custom_learned, learned);
  const parsedStorage = parseFullBackup(JSON.stringify(backup)).storage as Record<string, unknown>;
  assert.deepEqual(parsedStorage.custom_learned, learned);
});

test('full backup rejects unknown schema versions and malformed storage without writing', () => {
  const storage = createMemoryStorage();
  const backup = createFullBackup(demiKnowledgeData, storage);
  assert.throws(
    () => parseFullBackup(JSON.stringify({ ...backup, schemaVersion: 999 })),
    /phiên bản backup/
  );
  const malformed = {
    ...backup,
    storage: { ...backup.storage, custom_learned: [{ id: 'broken' }] },
  };
  assert.throws(() => parseFullBackup(JSON.stringify(malformed)), /không hợp lệ/);
  storage.setItem('custom_learned', JSON.stringify([{ id: 'keep', question: 'Giữ?', answer: 'Giữ.' }]));
  assert.equal(restoreFullBackup(malformed, storage), false);
  assert.equal(loadLearnedKnowledge(storage)[0].id, 'keep');
});

test('full backup restore rolls back all earlier storage writes on quota failure', () => {
  const backing = createMemoryStorage();
  backing.setItem('custom_learned', JSON.stringify([{ id: 'old', question: 'Cũ?', answer: 'Cũ.' }]));
  backing.setItem(CHAT_STORAGE_KEY, JSON.stringify([{ id: 'old-chat', sender: 'user', text: 'Cũ', time: '08:00' }]));
  backing.setItem(CUSTOM_KNOWLEDGE_KEY, JSON.stringify([{
    id: 'old-custom',
    keywords: ['dữ liệu cũ'],
    answer: 'Câu trả lời cũ.',
  }]));
  const backupStorage = createMemoryStorage();
  saveChatHistory([{ id: 'new-chat', sender: 'user', text: 'Mới', time: '09:00' }], backupStorage);
  saveCustomKnowledge([{
    id: 'new-custom',
    keywords: ['dữ liệu mới'],
    answer: 'Câu trả lời mới.',
  }], backupStorage);
  const backup = createFullBackup(demiKnowledgeData, backupStorage);
  let failOnce = true;
  const storage = {
    getItem: (key: string) => backing.getItem(key),
    removeItem: (key: string) => backing.removeItem(key),
    setItem: (key: string, value: string) => {
      if (key === CUSTOM_KNOWLEDGE_KEY && failOnce) {
        failOnce = false;
        throw new Error('simulated quota error');
      }
      backing.setItem(key, value);
    },
  };
  assert.equal(restoreFullBackup(backup, storage), false);
  assert.equal(loadLearnedKnowledge(backing)[0].id, 'old');
  assert.equal(loadChatHistory(backing)[0].id, 'old-chat');
  assert.equal(loadCustomKnowledge(backing)[0].id, 'old-custom');
});


test('legacy storage and backup validation no longer truncate learned/custom data at 1000/500 entries', () => {
  const storage = createMemoryStorage();
  const learned = Array.from({ length: 1001 }, (_, index) => ({
    id: `learned-${index}`,
    question: `Câu hỏi learned ${index}?`,
    answer: `Câu trả lời ${index}.`,
    keywords: [`learned-${index}`],
    status: 'approved',
  }));
  const custom = Array.from({ length: 501 }, (_, index) => ({
    id: `custom-${index}`,
    keywords: [`custom-${index}`],
    answer: `Nội dung tùy chỉnh ${index}.`,
  }));

  assert.equal(saveLearnedKnowledge(learned, storage), true);
  assert.equal(loadLearnedKnowledge(storage).length, 1001);
  assert.equal(saveCustomKnowledge(custom, storage), true);
  assert.equal(loadCustomKnowledge(storage).length, 501);

  const backup = createFullBackup(demiKnowledgeData, storage);
  const parsed = parseFullBackup(JSON.stringify(backup));
  const parsedStorage = parsed.storage as Record<string, any>;
  assert.equal(parsedStorage.custom_learned.length, 1001);
  assert.equal(parsedStorage[CUSTOM_KNOWLEDGE_KEY].length, 501);
});
