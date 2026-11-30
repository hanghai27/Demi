import test from 'node:test';
import assert from 'node:assert/strict';
import trafficSafetyData from '../data/trafficSafetyData.json' with {
  type: 'json',
};
import {
  CHAT_STORAGE_KEY,
  CUSTOM_KNOWLEDGE_BASE_KEY,
  CUSTOM_KNOWLEDGE_KEY,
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
    { id: 'u1', sender: 'user', text: 'Mức phạt nồng độ cồn?', time: '10:00' },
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
  assert.equal(loaded[0].text, 'Mức phạt nồng độ cồn?');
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
    JSON.stringify({ ...trafficSafetyData, qaData: [updated] })
  );
  assert.deepEqual(mergeKnowledgeEntries(loadCustomKnowledge(storage), imported), [
    updated,
  ]);
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), JSON.stringify([original]));
});

test('new base data replaces stale overrides but preserves learned entries', () => {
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

  assert.equal(saveCustomKnowledge([oldOverride, learnedEntry], storage), true);
  assert.deepEqual(
    loadCustomKnowledge(storage, 'base-v1', [oldOverride]),
    [learnedEntry]
  );
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'base-v1');
  assert.equal(
    saveCustomKnowledge([oldOverride, learnedEntry], storage, 'base-v1'),
    true
  );
  assert.deepEqual(
    loadCustomKnowledge(storage, 'base-v1', [oldOverride]),
    [oldOverride, learnedEntry]
  );

  assert.deepEqual(
    loadCustomKnowledge(storage, 'base-v2', [oldOverride]),
    [learnedEntry]
  );
  assert.deepEqual(
    loadCustomKnowledge(storage, 'base-v3', [oldOverride, learnedEntry]),
    []
  );
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_KEY), '[]');
  assert.equal(storage.getItem(CUSTOM_KNOWLEDGE_BASE_KEY), 'base-v3');
});

test('knowledge export keeps the source structure and import restores learned data', () => {
  const originalEntry = trafficSafetyData.qaData[0];
  const updatedBaseEntry = {
    ...originalEntry,
    answer: `${originalEntry.answer} Nội dung đã cập nhật.`,
  };
  const learnedEntry = {
    id: 'custom-round-trip',
    keywords: ['đường trơn'],
    answer: 'Giảm tốc độ và giữ khoảng cách.',
  };
  const exportData = createKnowledgeExport(trafficSafetyData, [
    updatedBaseEntry,
    learnedEntry,
  ]);

  assert.deepEqual(Object.keys(exportData), Object.keys(trafficSafetyData));
  assert.deepEqual(
    exportData.suggestedQuestions,
    trafficSafetyData.suggestedQuestions
  );
  assert.deepEqual(exportData.legalSources, trafficSafetyData.legalSources);
  assert.deepEqual(
    Object.keys(exportData.qaData[0]),
    Object.keys(trafficSafetyData.qaData[0])
  );
  assert.equal(
    exportData.qaData.length,
    trafficSafetyData.qaData.length + 1
  );

  const importedFile = parseKnowledgeFile(JSON.stringify(exportData));
  assert.deepEqual(importedFile, exportData);
  const importedEntries = importedFile.qaData;
  const restoredOverrides = getKnowledgeOverrides(
    trafficSafetyData.qaData,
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
    trafficSafetyData.qaData,
    trafficSafetyData.qaData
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
          ...trafficSafetyData,
          suggestedQuestions: [
            trafficSafetyData.suggestedQuestions[0],
            trafficSafetyData.suggestedQuestions[0],
          ],
        })
      ),
    /mã bị trùng/
  );
});
